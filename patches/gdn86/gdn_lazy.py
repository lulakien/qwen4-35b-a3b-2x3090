"""[gdnlazy] One-launch GDN spec decode for sm_86 with a lazy recurrent-state commit (QWEN4_GDN_LAZY=1).

Kernel (`_gdn_step_kernel`): causal_conv1d_update + gated delta rule + gated RMSNorm in one launch instead of three.
Every CTA convolves the channels it needs, the last CTA of a key head shifts that head's conv window, the last CTA of
a value head normalizes it. The cost of the three-kernel path is a chain of dependent small loads per token, so here
all loads are issued up front and the token loop runs on registers. Same fp32 arithmetic as main's kernels.

Lazy commit: stock vLLM stores the full fp32 recurrent state (1 MB per layer per rank) after EVERY token of a verify
step, so that the next step can start from the last accepted token. Here the running slot keeps a *base* state and a
step only appends its per-token update terms (decay, normalized k, beta * (v - S k)) to a small ring per request slot;
the next step replays the accepted ones on the base, and rewrites the base when the ring is full.
Per request slot (GPU, int32), all updated inside kernels the runner already launches every step:
  rep    >= 0: state = base (block in the running column) + `rep` log rows from `start`;
         -1  : stock layout, the state sits in block [running column + num_accepted - 1], the log is unused
  start  first live row of the ring
Everyone else who reads a state (block-boundary pre-copy, the copy that saves the exact state of a crossed block
boundary for the prefix cache, mixed prefill + decode steps) gets it rebuilt by the patched copy kernels in
v1/worker/mamba_utils.py. The conv window and PLE's short conv keep the stock protocol.

QWEN4_GDN_NOSCRATCH=1 (needs QWEN4_GDN_LAZY=1): nobody uses the per-draft-position state blocks any more, so the cache
manager (MambaManager, same variable) stops reserving them. Batches that mix prefill and verify rows then keep the verify
rows on this kernel too (`qwen_gdn_linear_attn.py`: `lz_mixed`) instead of materializing them for the stock kernels, and
`eager` rows (one-token prompt tails) store the state after their one real token into the running block. Invariant: rep < 0
implies num_accepted == 1, so no kernel looks past the running column.

QWEN4_GDN_LAZY=eager keeps the one-launch kernel but stores every state as stock does (no protocol change at all).
Tests: test_gdn_lazy.py, test_lazy_protocol.py.
"""
import os

import torch

from vllm.triton_utils import tl, triton

__import__("sys").path.insert(0, os.environ.get("QWEN4_SKINNY86_DIR", "/skinny86"))
import l2pf  # noqa: E402  [l2pf]
from l2pf import pf_role  # noqa: E402

MODE = os.environ.get("QWEN4_GDN_LAZY", "0")  # 0 = off, 1 = lazy commit, eager = one-launch kernel only
ENABLED = MODE in ("1", "eager")
NOSCRATCH = MODE == "1" and os.environ.get("QWEN4_GDN_NOSCRATCH", "0") == "1"  # keep in sync with MambaManager
CAP = 0  # ring rows per request, set in attach(): 16 for 8 verify tokens (DFlash2 k=7), 8 for 3 (MTP-2)
BV = int(os.environ.get("QWEN4_GDN_LAZY_BV", "8"))
WARPS = int(os.environ.get("QWEN4_GDN_LAZY_WARPS", "0"))  # 0 = 1 warp up to 4 verify tokens, else 2
MAX_TOKENS = 8  # tuples in the kernel hold 9 token rows and 9 log rows


@triton.jit
def replay_log(b_h, p_log, start, count, i_hv, o_v, o_k, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
               V: tl.constexpr, CAP: tl.constexpr):
    """b_h (rows o_v of value head i_hv) advanced by `count` logged tokens; same ops and order as the update."""
    LW: tl.constexpr = HV * V + H * K + HV
    i_h = i_hv // (HV // H)
    for r in range(count):
        p = p_log + ((start + r) % CAP) * LW
        decay = tl.load(p + HV * V + H * K + i_hv)
        b_v = tl.load(p + i_hv * V + o_v)
        b_k = tl.load(p + HV * V + i_h * K + o_k)
        # explicit fma: `h * decay + v * k` must round h * decay first, as the update below does (there the product
        # has a second use, here LLVM would otherwise be free to fuse the other pair)
        b_h = tl.math.fma(b_v[:, None], b_k[None, :], b_h * decay)
    return b_h


@triton.jit
def _hist(p, i, stride, c):
    return tl.load(p + i * stride + c)


@triton.jit
def _tok_row(p, t, n, stride, c):
    return tl.load(p + t * stride + c, mask=t < n, other=0.0)


@triton.jit
def _tok_scalar(p, t, n, stride):
    return tl.load(p + t * stride, mask=t < n, other=0.0).to(tl.float32)


@triton.jit
def _log_row(p_log, r, rep, start, off, LW: tl.constexpr, CAP: tl.constexpr):
    return tl.load(p_log + ((start + r) % CAP) * LW + off, mask=r < rep, other=0.0)


@triton.jit
def _log_scalar(p_log, r, rep, start, off, LW: tl.constexpr, CAP: tl.constexpr):
    return tl.load(p_log + ((start + r) % CAP) * LW + off, mask=r < rep, other=1.0)


@triton.jit
def _gdn_step_kernel(
    mixed_qkv, b, a, A_log, dt_bias, state, conv_state, conv_w, z, norm_weight,
    state_indices, cu_seqlens, num_accepted_tokens, row_ctl, log,
    out, sum_sq, cnt_norm, cnt_conv,
    stride_qkv_row, stride_b_row, stride_a_row, stride_state_slot, stride_conv_slot, stride_conv_tok,
    stride_w_dim, stride_z_row, stride_indices_row, max_reqs, scale, eps,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    MM: tl.constexpr, CAP: tl.constexpr, SIGMOID_GATE: tl.constexpr, ONE: tl.constexpr = False,
    pf=None, pfn=0, PF: tl.constexpr = 0, PFL: tl.constexpr = 128,
):
    """Grid (V // BV, requests, HV). See the module docstring; row_ctl rows: rep, start, request slot, eager."""
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    R: tl.constexpr = HV // H
    LW: tl.constexpr = HV * V + H * K + HV
    T: tl.constexpr = triton.next_power_of_2(MM)
    MR: tl.constexpr = min(CAP - MM, 9)  # most log rows a step can find; a step that could leave more rewrites the base
    i_h = i_hv // R
    p_idx = state_indices + i_n * stride_indices_row
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    slot0 = tl.load(p_idx).to(tl.int64)
    acc = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    rep = tl.load(row_ctl + i_n)
    start = tl.load(row_ctl + max_reqs + i_n)
    req = tl.load(row_ctl + 2 * max_reqs + i_n).to(tl.int64)
    eager = tl.load(row_ctl + 3 * max_reqs + i_n)
    n = (eos - bos).to(tl.int32)
    if n <= 0:
        return
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, K)
    u = tl.arange(0, T)
    live = u < n
    p_out = out + (bos * HV + i_hv) * V + o_v
    src = slot0
    if rep < 0:
        src = tl.load(p_idx + acc - 1, mask=(acc > 0) & (acc <= MM), other=0).to(tl.int64)
    if (src <= 0) | (slot0 <= 0):  # padding row (null block)
        for t in range(n):
            tl.store(p_out + t * HV * V, tl.zeros([BV], dtype=out.dtype.element_ty))
        return
    r0 = tl.maximum(rep, 0)

    # ---- all loads ------------------------------------------------------------------------------------------
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    S = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
    c_q, c_k = i_h * K + o_k, (H + i_h) * K + o_k
    c_v = 2 * H * K + i_hv * V + o_v
    p_conv = conv_state + slot0 * stride_conv_slot
    p_c0 = p_conv + (acc - 1) * stride_conv_tok
    p_x = mixed_qkv + bos * stride_qkv_row
    # conv window rows 0-2 (history) and 3.. (this step's tokens), log rows: tuples, so the loops below index registers
    X_q = (_hist(p_c0, 0, stride_conv_tok, c_q), _hist(p_c0, 1, stride_conv_tok, c_q), _hist(p_c0, 2, stride_conv_tok, c_q),
           _tok_row(p_x, 0, n, stride_qkv_row, c_q),
           _tok_row(p_x, 1, n, stride_qkv_row, c_q),
           _tok_row(p_x, 2, n, stride_qkv_row, c_q),
           _tok_row(p_x, 3, n, stride_qkv_row, c_q),
           _tok_row(p_x, 4, n, stride_qkv_row, c_q),
           _tok_row(p_x, 5, n, stride_qkv_row, c_q),
           _tok_row(p_x, 6, n, stride_qkv_row, c_q),
           _tok_row(p_x, 7, n, stride_qkv_row, c_q),
           _tok_row(p_x, 8, n, stride_qkv_row, c_q))
    X_k = (_hist(p_c0, 0, stride_conv_tok, c_k), _hist(p_c0, 1, stride_conv_tok, c_k), _hist(p_c0, 2, stride_conv_tok, c_k),
           _tok_row(p_x, 0, n, stride_qkv_row, c_k),
           _tok_row(p_x, 1, n, stride_qkv_row, c_k),
           _tok_row(p_x, 2, n, stride_qkv_row, c_k),
           _tok_row(p_x, 3, n, stride_qkv_row, c_k),
           _tok_row(p_x, 4, n, stride_qkv_row, c_k),
           _tok_row(p_x, 5, n, stride_qkv_row, c_k),
           _tok_row(p_x, 6, n, stride_qkv_row, c_k),
           _tok_row(p_x, 7, n, stride_qkv_row, c_k),
           _tok_row(p_x, 8, n, stride_qkv_row, c_k))
    X_v = (_hist(p_c0, 0, stride_conv_tok, c_v), _hist(p_c0, 1, stride_conv_tok, c_v), _hist(p_c0, 2, stride_conv_tok, c_v),
           _tok_row(p_x, 0, n, stride_qkv_row, c_v),
           _tok_row(p_x, 1, n, stride_qkv_row, c_v),
           _tok_row(p_x, 2, n, stride_qkv_row, c_v),
           _tok_row(p_x, 3, n, stride_qkv_row, c_v),
           _tok_row(p_x, 4, n, stride_qkv_row, c_v),
           _tok_row(p_x, 5, n, stride_qkv_row, c_v),
           _tok_row(p_x, 6, n, stride_qkv_row, c_v),
           _tok_row(p_x, 7, n, stride_qkv_row, c_v),
           _tok_row(p_x, 8, n, stride_qkv_row, c_v))
    W_q = (tl.load(conv_w + c_q * stride_w_dim), tl.load(conv_w + c_q * stride_w_dim + 1),
           tl.load(conv_w + c_q * stride_w_dim + 2), tl.load(conv_w + c_q * stride_w_dim + 3))
    W_k = (tl.load(conv_w + c_k * stride_w_dim), tl.load(conv_w + c_k * stride_w_dim + 1),
           tl.load(conv_w + c_k * stride_w_dim + 2), tl.load(conv_w + c_k * stride_w_dim + 3))
    W_v = (tl.load(conv_w + c_v * stride_w_dim), tl.load(conv_w + c_v * stride_w_dim + 1),
           tl.load(conv_w + c_v * stride_w_dim + 2), tl.load(conv_w + c_v * stride_w_dim + 3))
    x_a = (_tok_scalar(a + bos * stride_a_row + i_hv, 0, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 1, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 2, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 3, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 4, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 5, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 6, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 7, n, stride_a_row),
           _tok_scalar(a + bos * stride_a_row + i_hv, 8, n, stride_a_row))
    x_b = (_tok_scalar(b + bos * stride_b_row + i_hv, 0, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 1, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 2, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 3, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 4, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 5, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 6, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 7, n, stride_b_row),
           _tok_scalar(b + bos * stride_b_row + i_hv, 8, n, stride_b_row))
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    p_log = log + req * CAP * LW
    L_d = (_log_scalar(p_log, 0, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 1, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 2, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 3, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 4, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 5, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 6, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 7, rep, start, HV * V + H * K + i_hv, LW, CAP),
           _log_scalar(p_log, 8, rep, start, HV * V + H * K + i_hv, LW, CAP))
    L_v = (_log_row(p_log, 0, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 1, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 2, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 3, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 4, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 5, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 6, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 7, rep, start, i_hv * V + o_v, LW, CAP),
           _log_row(p_log, 8, rep, start, i_hv * V + o_v, LW, CAP))
    L_k = (_log_row(p_log, 0, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 1, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 2, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 3, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 4, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 5, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 6, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 7, rep, start, HV * V + i_h * K + o_k, LW, CAP),
           _log_row(p_log, 8, rep, start, HV * V + i_h * K + o_k, LW, CAP))

    if PF == 1:  # [l2pf] out_proj's weights, right after this CTA's own loads were issued
        pf_role(i_n * (NV * HV) + i_hv * NV + i_v, tl.num_programs(1) * (NV * HV), pf, pfn, PFL)

    # ---- base state: the logged updates, same fp32 ops and order as the original steps ----------------------------
    for r in tl.static_range(MR):
        if r < rep:
            S = tl.math.fma(L_v[r][:, None], L_k[r][None, :], S * L_d[r])
    if (src != slot0) | (r0 + MM > MR):  # (re)write the base; keep in sync with `lazy_advance`
        tl.store(state + slot0 * stride_state_slot + p_state, S)

    # v channels of the conv window have this CTA as their only reader: shift them now
    tl.debug_barrier()
    for i in tl.static_range(2 + MM):
        tl.store(p_conv + i * stride_conv_tok + c_v, X_v[1 + i], mask=i < 2 + n)

    # ---- the verify tokens, on registers ----------------------------------------------------------------------
    for t in tl.static_range(MM):
        if t < n:
            s_q = tl.zeros((K,), dtype=tl.float32)
            s_k = tl.zeros((K,), dtype=tl.float32)
            s_v = tl.zeros((BV,), dtype=tl.float32)
            for jj in tl.static_range(4):
                s_q += X_q[t + jj] * W_q[jj]
                s_k += X_k[t + jj] * W_k[jj]
                s_v += X_v[t + jj] * W_v[jj]
            qt = (s_q / (1 + tl.exp(-s_q))).to(mixed_qkv.dtype.element_ty).to(tl.float32)
            kt = (s_k / (1 + tl.exp(-s_k))).to(mixed_qkv.dtype.element_ty).to(tl.float32)
            vt = (s_v / (1 + tl.exp(-s_v))).to(mixed_qkv.dtype.element_ty).to(tl.float32)
            x = x_a[t] + bias
            decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x))
            beta = tl.sigmoid(x_b[t])
            qt = qt * tl.rsqrt(tl.sum(qt * qt) + 1e-6) * scale
            kt = kt * tl.rsqrt(tl.sum(kt * kt) + 1e-6)
            S *= decay
            dv = (vt - tl.sum(S * kt[None, :], 1)) * beta
            S = tl.math.fma(dv[:, None], kt[None, :], S)
            y = tl.sum(S * qt[None, :], 1).to(out.dtype.element_ty)
            tl.store(p_out + t * HV * V, y)
            y = y.to(tl.float32)
            tl.store(sum_sq + ((bos + t) * HV + i_hv) * NV + i_v, tl.sum(y * y))
            p_n = p_log + ((start + r0 + t) % CAP) * LW
            tl.store(p_n + i_hv * V + o_v, dv)
            if i_v == 0:
                tl.store(p_n + HV * V + H * K + i_hv, decay)
                if i_hv % R == 0:
                    tl.store(p_n + HV * V + i_h * K + o_k, kt)
            if ONE:  # no scratch blocks: an eager row has one real token (padding behind it is always rejected)
                if t == 0:
                    if eager != 0:
                        tl.store(state + slot0 * stride_state_slot + p_state, S)
            elif eager != 0:  # stock layout for this row: the state after every token
                dst = tl.load(p_idx + t).to(tl.int64)
                if dst > 0:
                    tl.store(state + dst * stride_state_slot + p_state, S)

    if PF == 2:  # [l2pf] same, after the token loop
        pf_role(i_n * (NV * HV) + i_hv * NV + i_v, tl.num_programs(1) * (NV * HV), pf, pfn, PFL)

    # ---- gated RMSNorm by the last CTA of the value head; q, k conv window by the last CTA of the key head ------
    tl.debug_barrier()
    last_n = tl.atomic_add(cnt_norm + i_n * HV + i_hv, 1, sem="acq_rel", scope="gpu") == NV - 1
    last_c = tl.atomic_add(cnt_conv + i_n * H + i_h, 1, sem="acq_rel", scope="gpu") == NV * R - 1
    if last_n:
        o_V = tl.arange(0, V)
        row = ((bos + u) * HV + i_hv)
        yo = tl.load(out + row[:, None] * V + o_V[None, :], mask=live[:, None], other=0.0, cache_modifier=".cg").to(tl.float32)
        ss = tl.load(sum_sq + row[:, None] * NV + tl.arange(0, NV)[None, :], mask=live[:, None], other=0.0, cache_modifier=".cg")
        g = tl.load(z + (bos + u)[:, None] * stride_z_row + i_hv * V + o_V[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        nw = tl.load(norm_weight + o_V).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(ss, axis=1) / V + eps)
        if SIGMOID_GATE:
            g = tl.sigmoid(g)
        else:
            g = g * tl.sigmoid(g)
        tl.store(out + row[:, None] * V + o_V[None, :], (yo * rstd[:, None] * nw[None, :] * g).to(out.dtype.element_ty),
                 mask=live[:, None])
        tl.atomic_xchg(cnt_norm + i_n * HV + i_hv, 0, sem="relaxed", scope="gpu")
    if last_c:
        i2 = tl.arange(0, 2)[:, None]
        h_q = tl.load(p_c0 + (1 + i2) * stride_conv_tok + c_q[None, :], cache_modifier=".cg")
        h_k = tl.load(p_c0 + (1 + i2) * stride_conv_tok + c_k[None, :], cache_modifier=".cg")
        y_q = tl.load(p_x + u[:, None] * stride_qkv_row + c_q[None, :], mask=live[:, None], other=0.0)
        y_k = tl.load(p_x + u[:, None] * stride_qkv_row + c_k[None, :], mask=live[:, None], other=0.0)
        tl.debug_barrier()
        tl.store(p_conv + i2 * stride_conv_tok + c_q[None, :], h_q)
        tl.store(p_conv + i2 * stride_conv_tok + c_k[None, :], h_k)
        tl.store(p_conv + (2 + u)[:, None] * stride_conv_tok + c_q[None, :], y_q, mask=live[:, None])
        tl.store(p_conv + (2 + u)[:, None] * stride_conv_tok + c_k[None, :], y_k, mask=live[:, None])
        tl.atomic_xchg(cnt_conv + i_n * H + i_h, 0, sem="relaxed", scope="gpu")


@triton.jit
def lazy_advance(rep, start, acc, MM: tl.constexpr, CAP: tl.constexpr):
    """(rep, start) after a lazy step that accepted `acc` tokens; mirrors the base-write rule of the kernel."""
    r0 = tl.maximum(rep, 0)
    rebased = (rep < 0) | (r0 + MM > min(CAP - MM, 9))
    return tl.where(rebased, acc, r0 + acc), tl.where(rebased, (start + r0) % CAP, start)


class LazyState:
    """Process-wide counters shared by the runner's state kernels and every GDN layer's decode kernel."""

    def __init__(self, max_reqs: int, H: int, HV: int, K: int, V: int, device) -> None:
        self.max_reqs, self.H, self.HV, self.K, self.V = max_reqs, H, HV, K, V
        # per request slot: rep, start, rep snapshot (for kernels whose programs race with the rep reset)
        self.ctr = torch.zeros((3, max_reqs), dtype=torch.int32, device=device)
        self.ctr[0].fill_(-1)
        self.ctr[2].fill_(-1)
        # per batch row of the current step: rep, start, request slot, eager (store the state after every token).
        # Stock behaviour until the runner writes it (warm-up and graph capture run before any request).
        self.row_ctl = torch.zeros((4, max_reqs), dtype=torch.int32, device=device)
        self.row_ctl[0].fill_(-1)
        self.row_ctl[2].copy_(torch.arange(max_reqs))
        self.row_ctl[3].fill_(1)
        # `row_ctl` columns of the verify rows of a batch that also has prefill rows (QWEN4_GDN_NOSCRATCH)
        self.mixed_ctl: torch.Tensor | None = None
        self.log: torch.Tensor | None = None
        # CTA arrival counters of the fused norm / conv-window shift; zero between launches (one stream)
        self.cnt = torch.zeros((2, max_reqs * max(H, HV)), dtype=torch.int32, device=device)


STATE: LazyState | None = None  # set when the lazy commit is on; the runner's state kernels key on it
KERNEL_STATE: LazyState | None = None


def ring_rows(verify_tokens: int) -> int:
    """At least two verify steps, so a step never writes ring rows it is still reading."""
    return triton.next_power_of_2(2 * verify_tokens)


def warps(verify_tokens: int) -> int:
    return WARPS or (1 if verify_tokens <= 4 else 2)


def unsupported_reason(layer, vllm_config) -> str | None:
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    pc = vllm_config.parallel_config
    if not vllm_config.cache_config.enable_prefix_caching:
        return "needs prefix caching (the runner's align kernels carry the counters)"
    if not layer.enable_fused_gdn_spec_decode or layer.speculative_config is None:
        return "needs the fused spec-decode path"
    if vllm_config.num_speculative_tokens + 1 > MAX_TOKENS:
        return f"more than {MAX_TOKENS} verify tokens"
    if pc.pipeline_parallel_size != 1 or pc.use_ubatching:
        return "no pipeline parallelism or ubatching"
    if layer.conv1d.bias is not None or layer.conv_kernel_size != 4 or layer.activation not in ("silu", "swish"):
        return "conv shape"
    if is_conv_state_dim_first():
        return "conv state layout"
    if layer.get_state_dtype()[1] != torch.float32 or layer.beta_scale != 1.0:
        return "fp32 state only"
    if layer.num_v_heads % layer.num_k_heads:
        return "head layout"
    # A connector reads only block-boundary states the cache manager hands off, and those are always materialized.
    if getattr(vllm_config, "kv_transfer_config", None) is not None and os.environ.get("QWEN4_GDN_LAZY_CONNECTOR") != "1":
        return "KV connector"
    return None


def attach(layer, vllm_config) -> None:
    """Allocate the layer's update log (counted as model memory, so the KV pool shrinks by it)."""
    global STATE, KERNEL_STATE, CAP
    CAP = ring_rows(vllm_config.num_speculative_tokens + 1)
    H, HV = layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
    K, V = layer.head_k_dim, layer.head_v_dim
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    device = layer.norm.weight.device
    if KERNEL_STATE is None:
        KERNEL_STATE = LazyState(max_reqs, H, HV, K, V, device)
        if MODE == "1":
            STATE = KERNEL_STATE
    lz = KERNEL_STATE
    assert (lz.H, lz.HV, lz.K, lz.V, lz.max_reqs) == (H, HV, K, V, max_reqs)
    if lz.log is None or MODE == "1":  # eager: nobody reads the log, all layers write the same scratch
        lz.log = torch.zeros((max_reqs, CAP, HV * V + H * K + HV), dtype=torch.float32, device=device)
    layer._lz_log = lz.log


_PF_BYTES = l2pf.SPEC.get("gdnout", 0)
_PF_MODE = int(os.environ.get("QWEN4_L2PF_GDN_MODE", "2"))
_PF_MAXTOK = int(os.environ.get("QWEN4_L2PF_GDN_MAXTOK", "4"))


def _pf_args(layer, MM: int) -> dict:
    """[l2pf] QWEN4_L2PF gdnout=MB: this kernel preloads the first MB of out_proj's weight, the GEMV right after it.
    Only up to QWEN4_L2PF_GDN_MAXTOK (4) verify tokens: with 8 the step kernel itself gets slower by more than it saves."""
    if not _PF_BYTES or MM > _PF_MAXTOK:
        return {}
    w = layer.out_proj.weight
    l2pf.once("GDN out_proj preloaded by the GDN step")
    w = w.view(-1).view(torch.int8)[:_PF_BYTES]
    return dict(pf=w, pfn=w.numel(), PF=_PF_MODE)


def decode(*, layer, mixed_qkv, a, b, state_indices, cu_seqlens, num_accepted_tokens, conv_state, state,
           output_gate, out, row_ctl=None) -> None:
    """conv + gated delta rule + gated RMSNorm of one verify step. conv_state: [slots, tokens, channels]."""
    lz = KERNEL_STATE
    row_ctl = lz.row_ctl if row_ctl is None else row_ctl
    n, HV, V = out.shape
    nreq, MM = state_indices.shape
    w = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
    assert nreq <= lz.max_reqs and V % BV == 0
    assert out.is_contiguous() and mixed_qkv.stride(1) == 1 and a.stride(1) == 1 and b.stride(1) == 1
    assert mixed_qkv.shape[1] == 2 * lz.H * lz.K + HV * V == conv_state.shape[2] and conv_state.stride(2) == 1
    assert state.stride(1) == V * lz.K and state.stride(2) == lz.K and state.stride(3) == 1
    assert output_gate.stride(2) == 1 and output_gate.stride(1) == V and w.stride(1) == 1
    assert state_indices.stride(1) == 1 and mixed_qkv.dtype == conv_state.dtype == out.dtype == torch.bfloat16
    sum_sq = torch.empty((n, HV, V // BV), dtype=torch.float32, device=out.device)
    _gdn_step_kernel[(V // BV, nreq, HV)](
        mixed_qkv, b, a, layer.A_log, layer.dt_bias, state, conv_state, w, output_gate, layer.norm.weight,
        state_indices, cu_seqlens, num_accepted_tokens, row_ctl, layer._lz_log, out, sum_sq, lz.cnt[0], lz.cnt[1],
        mixed_qkv.stride(0), b.stride(0), a.stride(0), state.stride(0), conv_state.stride(0), conv_state.stride(1),
        w.stride(0), output_gate.stride(0), state_indices.stride(0), row_ctl.stride(0), lz.K ** -0.5,
        layer.layer_norm_epsilon, **_pf_args(layer, MM), H=lz.H, HV=HV, K=lz.K, V=V, BV=BV, MM=MM, CAP=CAP,
        SIGMOID_GATE=layer.norm.activation == "sigmoid", ONE=NOSCRATCH, num_warps=warps(MM))
