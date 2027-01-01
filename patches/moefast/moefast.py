"""moefast: fused, deterministic small-M MoE routing for sm_86 (Qwen4-35B-A3B, Marlin W4A16 experts).

Stock, per MoE layer: router GEMM (skinny86 split-K Triton kernel, or cuBLAS) -> topk_softmax (topkGating) ->
moe_align_block_size (moe_align + count_and_sort), whose CUDA op places routes with atomics (run-to-run order).

moefast, for 1 <= M <= MAX_M tokens (default 8; MoERunner hook, patched moe_runner.py):
  * M = 3..4 with the skinny86 overlay (the stock gate runs skinny86's tiles there): ONE kernel. Grid =
    skinny86's (E / BN, SPLIT_K) tiles with skinny86's exact GEMM arithmetic (same tl.dot tiles, fp32 split-K
    partials summed in split order by the last CTA of each tile, bf16 rounding), so the router logits are bitwise
    the stock ones; the last tile CTA (arrival counter, acq_rel) then runs the routing tail below.
  * other M <= MAX_M (and any M without skinny86): the stock gate GEMM, then ONE kernel running the routing tail
    (faster than the fused kernel there: see FUSED_WARPS). The fused kernel is correct at every M <= 16.
Routing tail (one CTA, one token row per warp): softmax with topkGatingSoftmax's arithmetic (CUDA expf; per
thread 8 experts summed in order, xor butterfly over 32 lanes; p = e * (1 / sum)); top-8 by repeated argmax on
int32 keys (bf16 logit order, lower expert id on ties), which equals stock's p order (ties -> lower id) whenever
no selected/next logit is within 2^-11 of zero (monotone exp, no rounding collisions); rows that fail that
check rerun the exact fp32 loop on p. w = p * (1 / selected_sum) as stock. Then the Marlin alignment from a
per-expert row bitmask (count = popc, rank = popc of earlier rows): experts ascending, segments padded to
block_size, routes in flattened (token * top_k + k) order inside a segment, tail sorted_ids = numel, tail
expert_ids = -1 (the `detalign` layout). No atomics place anything: bit-repeatable; CUDA-graph capturable
(no host sync, per-stream persistent scratch, outputs allocated per call like stock).

topk_weights / topk_ids are bitwise equal to torch.ops._moe_C.topk_softmax on the stock gate's logits (padding
rows -> id -1). The alignment is stashed for the next fused_marlin_moe call (patched marlin_moe.py), keyed by the
topk_ids storage, consumed once. Any other Marlin call (M > MAX_M, ids moefast did not produce) gets detalign's
Triton kernel (copied below) via `align()`, so with QWEN4_MOEFAST=1 the MoE routing is deterministic at every M
(QWEN4_MOEFAST_DETALIGN=0 keeps the stock op for those calls).
"""
import os
import sys

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

try:
    sys.path.insert(0, os.environ.get("QWEN4_SKINNY86_DIR", "/skinny86"))
    import l2pf as _l2pf
except ImportError:
    _l2pf = None

ENABLED = os.environ.get("QWEN4_MOEFAST", "0") == "1"
DET_ALIGN_LARGE = os.environ.get("QWEN4_MOEFAST_DETALIGN", "1") == "1"
FUSE_GEMV = os.environ.get("QWEN4_MOEFAST_FUSE", "1") == "1"  # 0: always stock gate GEMM + routing kernel
# largest M routed by moefast (<= 16: scratch / row tile). Default 8: the one-CTA routing tail costs ~3.2 us at
# M <= 4 and ~4.1 us at M = 8 but ~6.4 us at M = 16, where stock gate + topk_softmax + detalign's kernel is faster
MAX_M = min(16, int(os.environ.get("QWEN4_MOEFAST_MAX_M", "8")))
E_SUPPORTED = 256  # topkGating<VPT=8, 256, ...> on bf16 logits: the summation order reproduced below
# Per row bucket TBM = max(2, next_pow2(M)), from a graph-timed sweep on the 3090 (notes/moefast.md): the tail is
# fastest with one warp per token row; fusing it behind the gate GEMM only pays at TBM = 4 (the fused CTA then has
# 4 warps; with 8 the GEMM tiles slow down, with 2 the tail does). Buckets missing from FUSED_WARPS run the stock
# gate GEMM + the routing kernel. The fused GEMM tiles keep skinny86's per-element arithmetic at any warp count.
FUSED_WARPS = {4: 4}
TAIL_WARPS = {2: 2, 4: 4, 8: 8, 16: 16}
_LL_GEMM_MOD = "vllm.models.qwen4_exp.nvidia.low_latency_gemm"
TINY = tl.constexpr(0.00048828125)  # 2^-11: logits closer to 0 than this may collide in p = exp(.) -> exact fallback


# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _tail(lg_ptr, ls_m, M, pad_ptr, w_out, id_out, scr_ptr, sorted_ptr, eids_ptr, ntp_ptr, max_sorted, max_blocks,
          E: tl.constexpr, TOPK: tl.constexpr, BS: tl.constexpr, TBM: tl.constexpr, HAS_PAD: tl.constexpr,
          RENORM: tl.constexpr, FILL: tl.constexpr, CG: tl.constexpr):
    TPR: tl.constexpr = E // 8  # threads per row in topkGatingSoftmax (8 bf16 experts per 16-byte load)
    R: tl.constexpr = TBM * TOPK
    rows = tl.arange(0, TBM)
    rmask = rows < M
    cols = tl.arange(0, E)
    raw = tl.load(lg_ptr + rows[:, None] * ls_m + cols[None, :], mask=rmask[:, None], other=0.0,
                  cache_modifier=CG)
    v = raw.to(tl.float32)
    mx = tl.max(v, axis=1)
    e = libdevice.exp(v - mx[:, None])  # = CUDA expf
    # row sum in the stock order: per thread x0 + x1 + ... + x7, then xor butterfly (lanes i, i ^ 16, ... ^ 1)
    a0, a1 = tl.split(tl.reshape(e, [TBM, TPR, 4, 2]))  # a0 = x0, x2, x4, x6; a1 = x1, x3, x5, x7
    b0, b1 = tl.split(tl.reshape(a0, [TBM, TPR, 2, 2]))  # b0 = x0, x4; b1 = x2, x6
    c0, c1 = tl.split(tl.reshape(a1, [TBM, TPR, 2, 2]))  # c0 = x1, x5; c1 = x3, x7
    x0, x4 = tl.split(b0)
    x2, x6 = tl.split(b1)
    x1, x5 = tl.split(c0)
    x3, x7 = tl.split(c1)
    s = x0 + x1
    s = s + x2
    s = s + x3
    s = s + x4
    s = s + x5
    s = s + x6
    s = s + x7
    if TPR >= 32:
        s = tl.sum(tl.reshape(s, [TBM, 2, 16]), axis=1)
    if TPR >= 16:
        s = tl.sum(tl.reshape(s, [TBM, 2, 8]), axis=1)
    if TPR >= 8:
        s = tl.sum(tl.reshape(s, [TBM, 2, 4]), axis=1)
    if TPR >= 4:
        s = tl.sum(tl.reshape(s, [TBM, 2, 2]), axis=1)
    if TPR >= 2:
        s = tl.sum(tl.reshape(s, [TBM, 2, 1]), axis=1)
    recip = libdevice.div_rn(tl.full([TBM], 1.0, tl.float32), tl.reshape(s, [TBM]))  # IEEE, as stock
    p = e * recip[:, None]
    # top-k on int32 keys: order-preserving 16-bit image of the bf16 logit, then 255 - expert (lower id wins)
    vb = raw.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    key = (tl.where(vb >= 0x8000, vb ^ 0xFFFF, vb | 0x8000) << 8) | (E - 1 - cols)[None, :]
    kk = tl.arange(0, TOPK)
    ids2 = tl.zeros([TBM, TOPK], tl.int32)
    w2 = tl.zeros([TBM, TOPK], tl.float32)
    kid = tl.full([TBM, E], -1, tl.int32)  # selection order of each expert, -1 = not selected
    ssum = tl.zeros([TBM], tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.max(key, axis=1)
        hit = key == best[:, None]
        wk = tl.max(tl.where(hit, p, -1.0), axis=1)  # p of the winner (off the key chain's critical path)
        ids2 = tl.where(kk[None, :] == k, (E - 1 - (best & 255))[:, None], ids2)
        w2 = tl.where(kk[None, :] == k, wk[:, None], w2)
        ssum = ssum + wk
        kid = tl.where(hit, k, kid)
        key = tl.where(hit, -1, key)
    active = rmask
    if HAS_PAD:  # CUDA-graph padding rows: expert id -1 (as stock), no routes, exempt from the check below
        active = rmask & (tl.load(pad_ptr + rows, mask=rmask, other=0).to(tl.int32) == 0)
    nxt = tl.max(key, axis=1)
    risky = (((kid >= 0) | (key == nxt[:, None])) & ((tl.abs(v) < TINY) | (p == 0.0))) & active[:, None]
    if tl.max(tl.max(risky.to(tl.int32), axis=1), axis=0) > 0:
        # rare: a selected (or the next) logit is ~0, so exp may map distinct logits to equal p; redo all rows
        # with stock's own loop on p (max p, then lowest expert id among equal p; removed -> -10000)
        pk = p
        ssum = tl.zeros([TBM], tl.float32)
        kid = tl.full([TBM, E], -1, tl.int32)
        for k in tl.static_range(TOPK):
            bp = tl.max(pk, axis=1)
            idx = tl.min(tl.where(pk == bp[:, None], cols[None, :], E), axis=1)
            ids2 = tl.where(kk[None, :] == k, idx[:, None], ids2)
            w2 = tl.where(kk[None, :] == k, bp[:, None], w2)
            ssum = ssum + bp
            hit = cols[None, :] == idx[:, None]
            kid = tl.where(hit, k, kid)
            pk = tl.where(hit, -10000.0, pk)
    if RENORM:  # stock: scale = routed_scaling_factor (1.0) / denom (IEEE), then w *= scale
        w2 = w2 * libdevice.div_rn(tl.full([TBM], 1.0, tl.float32), tl.where(ssum > 0.0, ssum, 1.0))[:, None]
    if HAS_PAD:
        ids2 = tl.where(active[:, None], ids2, -1)
    route2 = rows[:, None] * TOPK + kk[None, :]
    tl.store(w_out + route2, w2, mask=rmask[:, None])
    tl.store(id_out + route2, ids2, mask=rmask[:, None])
    # --- alignment: per-expert bitmask of the rows that picked it; count = popc, rank = popc(earlier rows)
    colbits = tl.sum(tl.where((kid >= 0) & active[:, None], 1 << rows[:, None], 0), axis=0)
    padded = (libdevice.popc(colbits) + BS - 1) // BS * BS
    offs = tl.cumsum(padded, axis=0) - padded
    total = tl.sum(padded, axis=0)
    tl.store(scr_ptr + cols, colbits)
    tl.store(scr_ptr + E + cols, offs)
    numel = M * TOPK
    lane = tl.arange(0, FILL)
    for start in range(0, max_sorted, FILL):
        tl.store(sorted_ptr + start + lane, tl.full([FILL], 0, tl.int32) + numel, mask=start + lane < max_sorted)
    for start in range(0, max_blocks, FILL):
        tl.store(eids_ptr + start + lane, tl.full([FILL], -1, tl.int32), mask=start + lane < max_blocks)
    tl.debug_barrier()
    rr = tl.arange(0, R)
    idf = tl.reshape(tl.where(active[:, None], ids2, -1), [R])
    ok = idf >= 0
    ids_ok = tl.where(ok, idf, 0)
    cb = tl.load(scr_ptr + ids_ok, mask=ok, other=0)
    pos = tl.load(scr_ptr + E + ids_ok, mask=ok, other=0) + libdevice.popc(cb & ((1 << (rr // TOPK)) - 1))
    tl.store(sorted_ptr + pos, rr, mask=ok)
    tl.store(eids_ptr + pos // BS, idf, mask=ok)
    tl.store(ntp_ptr, total)


@triton.jit
def _moefast_kernel(x_ptr, w_ptr, part_ptr, lg_ptr, cnt_ptr, pad_ptr, w_out, id_out, scr_ptr, sorted_ptr,
                    eids_ptr, ntp_ptr, M, K, sxm, swn, ls_m, max_sorted, max_blocks,
                    E: tl.constexpr, TOPK: tl.constexpr, BS: tl.constexpr, TBM: tl.constexpr,
                    HAS_PAD: tl.constexpr, RENORM: tl.constexpr, FILL: tl.constexpr, FUSE: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr, EVEN_K: tl.constexpr,
                    NT: tl.constexpr):
    if FUSE:
        BM: tl.constexpr = 16
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        # ---- skinny86 _skinny_kernel arithmetic (bitwise-identical router logits)
        rm = tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        k_per = tl.cdiv(K, SPLIT_K * BK) * BK
        k_lo = pid_k * k_per
        k_hi = tl.minimum(k_lo + k_per, K)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        m_mask = rm[:, None] < M
        n_mask = rn[:, None] < E
        for k0 in range(k_lo, k_hi, BK):
            kq = k0 + rk
            if EVEN_K:
                x = tl.load(x_ptr + rm[:, None] * sxm + kq[None, :], mask=m_mask, other=0.0)
                w = tl.load(w_ptr + rn[:, None] * swn + kq[None, :], mask=n_mask, other=0.0,
                            eviction_policy="evict_first")
            else:
                km = kq[None, :] < k_hi
                x = tl.load(x_ptr + rm[:, None] * sxm + kq[None, :], mask=m_mask & km, other=0.0)
                w = tl.load(w_ptr + rn[:, None] * swn + kq[None, :], mask=n_mask & km, other=0.0,
                            eviction_policy="evict_first")
            acc = tl.dot(x, tl.trans(w), acc)
        omask = m_mask & (rn[None, :] < E)
        tl.store(part_ptr + (pid_k * BM + rm[:, None]) * E + rn[None, :], acc, mask=omask)
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:  # last split of this expert tile: split-order sum -> bf16 logits
            tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):
                tot += tl.load(part_ptr + (s * BM + rm[:, None]) * E + rn[None, :], mask=omask, other=0.0,
                               cache_modifier=".cg")
            tl.store(lg_ptr + rm[:, None] * E + rn[None, :], tot.to(tl.bfloat16), mask=omask)
            tl.atomic_xchg(cnt_ptr + pid_n, 0, sem="relaxed", scope="gpu")
            tl.debug_barrier()
            done = tl.atomic_add(cnt_ptr + NT, 1, sem="acq_rel", scope="gpu")
            if done == NT - 1:  # last tile: every logit is in; route + align, then reset
                _tail(lg_ptr, E, M, pad_ptr, w_out, id_out, scr_ptr, sorted_ptr, eids_ptr, ntp_ptr, max_sorted,
                      max_blocks, E, TOPK, BS, TBM, HAS_PAD, RENORM, FILL, ".cg")
                tl.atomic_xchg(cnt_ptr + NT, 0, sem="relaxed", scope="gpu")
    else:
        _tail(lg_ptr, ls_m, M, pad_ptr, w_out, id_out, scr_ptr, sorted_ptr, eids_ptr, ntp_ptr, max_sorted,
              max_blocks, E, TOPK, BS, TBM, HAS_PAD, RENORM, FILL, "")


# detalign's kernel (patches/detalign/moe_align_block_size.py), copied so moefast is self-contained; used for
# M > 16. Routes with ids outside [0, E) (padding rows, id -1) are skipped like the stock op does.
@triton.jit
def _det_align_kernel(
    topk_ptr, sorted_ptr, expert_ids_ptr, ntp_ptr, numel, max_sorted, max_blocks,
    E: tl.constexpr, EP2: tl.constexpr, BS: tl.constexpr, CHUNK: tl.constexpr,
):
    e = tl.program_id(0)
    lane = tl.arange(0, CHUNK)
    counts = tl.zeros([EP2], tl.int32)
    for start in range(0, numel, CHUNK):
        offs = start + lane
        x = tl.load(topk_ptr + offs, mask=offs < numel, other=-1).to(tl.int32)
        m = (x >= 0) & (x < E)
        counts += tl.histogram(tl.where(m, x, 0), EP2, mask=m)
    eidx = tl.arange(0, EP2)
    padded = tl.where(eidx < E, (counts + BS - 1) // BS * BS, 0)
    offset = tl.sum(tl.where(eidx < e, padded, 0))
    total = tl.sum(padded)
    my_cnt = tl.sum(tl.where(eidx == e, counts, 0))
    my_pad = tl.sum(tl.where(eidx == e, padded, 0))
    if my_cnt > 0:
        run = 0
        for start in range(0, numel, CHUNK):
            offs = start + lane
            x = tl.load(topk_ptr + offs, mask=offs < numel, other=-1).to(tl.int32)
            hit = x == e
            h = hit.to(tl.int32)
            rank = tl.cumsum(h, 0) - 1 + run
            tl.store(sorted_ptr + offset + rank, offs.to(tl.int32), mask=hit)
            run += tl.sum(h)
        for start in range(0, my_pad, CHUNK):
            offs = start + lane
            tl.store(sorted_ptr + offset + offs, numel, mask=(offs >= my_cnt) & (offs < my_pad))
        for start in range(0, my_pad // BS, CHUNK):
            offs = start + lane
            tl.store(expert_ids_ptr + offset // BS + offs, e, mask=offs < my_pad // BS)
    if e == 0:
        tl.store(ntp_ptr, total)
        for start in range(total, max_sorted, CHUNK):
            offs = start + lane
            tl.store(sorted_ptr + offs, numel, mask=offs < max_sorted)
        for start in range(total // BS, max_blocks, CHUNK):
            offs = start + lane
            tl.store(expert_ids_ptr + offs, -1, mask=offs < max_blocks)


# ------------------------------------------------------------------------------------------------ host side
def marlin_block_size(m: int, topk: int, num_experts: int) -> int:
    """fused_marlin_moe's block_size_m choice (experts/marlin_moe.py), for E == global_num_experts."""
    for bs in (8, 16, 32, 48, 64):
        if m * topk / num_experts / bs < 0.9:
            break
    return bs


def align_sizes(numel: int, num_experts: int, block_size: int) -> tuple[int, int]:
    """Stock moe_align_block_size buffer sizes (pad_sorted_ids=False)."""
    max_sorted = numel + num_experts * (block_size - 1)
    if numel < num_experts:
        max_sorted = min(numel * block_size, max_sorted)
    return max_sorted, triton.cdiv(max_sorted, block_size)


_WS: dict = {}


def _workspace(device: torch.device, E: int, split_k: int):
    """Per-(device, stream) scratch: split-K partials, bf16 logits, arrival counters (zero between calls: the
    last CTAs reset them), per-expert bitmask/offsets. Allocated on first use; if that happens inside CUDA-graph
    capture the zero-fill is captured too and simply re-runs on replay."""
    key = (device, torch.cuda.current_stream(device).cuda_stream, E, split_k)
    ws = _WS.get(key)
    if ws is None:
        ws = _WS[key] = (
            torch.empty(max(split_k, 1) * 16 * E, dtype=torch.float32, device=device),
            torch.empty(16 * E, dtype=torch.bfloat16, device=device),
            torch.zeros(E + 1, dtype=torch.int32, device=device),
            torch.empty(2 * E, dtype=torch.int32, device=device),
        )
    return ws


def route(x: torch.Tensor | None, gate_weight: torch.Tensor | None, logits: torch.Tensor | None, top_k: int,
          renormalize: bool, is_padding: torch.Tensor | None, tiles=None):
    """Routing for 1 <= M <= 16 tokens. Fused: (x [M, K] bf16, gate_weight [256, K] bf16, tiles = skinny86 plan
    (BN, BK, SPLIT_K, ...)); else `logits` = the stock gate output (bf16 [M, 256]). Returns (topk_weights fp32
    [M, k], topk_ids int32 [M, k], (sorted_token_ids, expert_ids, num_tokens_post_padded, block_size)) with
    block_size = fused_marlin_moe's choice for M."""
    fuse = logits is None
    src = x if fuse else logits
    M = src.shape[0]
    E = gate_weight.shape[0] if fuse else logits.shape[1]
    dev = src.device
    bs = marlin_block_size(M, top_k, E)
    numel = M * top_k
    max_sorted, max_blocks = align_sizes(numel, E, bs)
    topk_w = torch.empty((M, top_k), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((M, top_k), dtype=torch.int32, device=dev)
    sorted_ids = torch.empty((max_sorted,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
    ntp = torch.empty((1,), dtype=torch.int32, device=dev)
    tbm = row_bucket(M)
    common = dict(E=E, TOPK=top_k, BS=bs, TBM=tbm, HAS_PAD=is_padding is not None, RENORM=bool(renormalize),
                  FILL=max(32, min(1024, triton.next_power_of_2(max(max_sorted, max_blocks)))))
    pad = is_padding if is_padding is not None else topk_ids
    if fuse:
        bn, bk, sk = tiles[:3]
        part, lg, cnt, scr = _workspace(dev, E, sk)
        K = x.shape[1]
        nt = triton.cdiv(E, bn)
        _moefast_kernel[(nt, sk)](
            x, gate_weight, part, lg, cnt, pad, topk_w, topk_ids, scr, sorted_ids, expert_ids, ntp,
            M, K, x.stride(0), gate_weight.stride(0), E, max_sorted, max_blocks,
            FUSE=True, BN=bn, BK=bk, SPLIT_K=sk, EVEN_K=(K % (sk * bk) == 0), NT=nt, num_warps=FUSED_WARPS.get(tbm, 4),
            num_stages=tiles[4] if len(tiles) > 4 else 3, **common)
    else:
        _, _, _, scr = _workspace(dev, E, 1)
        _moefast_kernel[(1,)](
            logits, logits, logits, logits, ntp, pad, topk_w, topk_ids, scr, sorted_ids, expert_ids, ntp,
            M, 0, 0, 0, logits.stride(0), max_sorted, max_blocks,
            FUSE=False, BN=16, BK=16, SPLIT_K=2, EVEN_K=True, NT=1, num_warps=TAIL_WARPS[tbm], **common)
    return topk_w, topk_ids, (sorted_ids, expert_ids, ntp, bs)


def det_align(topk_ids: torch.Tensor, num_experts: int, block_size: int):
    """detalign layout for any M (stock buffer sizes)."""
    numel = topk_ids.numel()
    max_sorted, max_blocks = align_sizes(numel, num_experts, block_size)
    dev = topk_ids.device
    sorted_ids = torch.empty((max_sorted,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
    ntp = torch.empty((1,), dtype=torch.int32, device=dev)
    _det_align_kernel[(num_experts,)](
        topk_ids.reshape(-1), sorted_ids, expert_ids, ntp, numel, max_sorted, max_blocks,
        E=num_experts, EP2=triton.next_power_of_2(num_experts), BS=block_size,
        CHUNK=256 if numel <= 256 else 1024, num_warps=4,
    )
    return sorted_ids, expert_ids, ntp


# ------------------------------------------------------------------------------------------------ vLLM hooks
_STASH = None  # (topk_ids, num_experts, sorted_ids, expert_ids, ntp, block_size) for the next Marlin call


def stash(topk_ids, num_experts, align_res):
    global _STASH
    sorted_ids, expert_ids, ntp, bs = align_res
    _STASH = (topk_ids, num_experts, sorted_ids, expert_ids, ntp, bs)


def align(topk_ids: torch.Tensor, block_size: int, num_experts: int, expert_map):
    """Called by fused_marlin_moe in place of moe_align_block_size. Returns the stashed alignment of the fused
    router when it matches, detalign's layout otherwise, or None to let the stock op run (expert_map set)."""
    global _STASH
    st, _STASH = _STASH, None
    if expert_map is not None or not topk_ids.is_cuda:
        return None
    if (st is not None and st[0].data_ptr() == topk_ids.data_ptr() and st[0].shape == topk_ids.shape
            and st[0].dtype == topk_ids.dtype and st[1] == num_experts and st[5] == block_size):
        return st[2], st[3], st[4]
    if not DET_ALIGN_LARGE:
        return None
    return det_align(topk_ids, num_experts, block_size)


def row_bucket(M: int) -> int:
    return max(2, triton.next_power_of_2(M))


def _fuse_tiles(runner, E: int, K: int, M: int):
    """skinny86's plan for the router GEMM at this M if the stock gate would run it (then the fused kernel
    reproduces its logits bitwise), else None (stock gate GEMM + routing kernel)."""
    if not FUSE_GEMV or row_bucket(M) not in FUSED_WARPS:
        return None
    llg = sys.modules.get(_LL_GEMM_MOD)
    sk86 = getattr(llg, "_SKINNY86", None) if llg is not None else None
    if sk86 is None or type(runner.gate.quant_method).__name__ != "Qwen4ExpLowLatencyLinearMethod":
        return None
    cfg = sk86.plan_for(E, K, M)
    if cfg is None or cfg[2] < 2 or K % 16:
        return None  # the fused kernel needs split-K (>= 2 CTAs per tile); every current plan has SPLIT_K = 8
    return tuple(cfg)


def _static_ok(runner):
    """Per-layer eligibility (first call). Anything unusual -> None -> stock path."""
    try:
        import vllm.envs as envs
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
    except Exception:
        return None
    gate, router = runner.gate, runner.router
    w = getattr(gate, "weight", None)
    if not (ENABLED and gate is not None and not runner._fse_fuse_gate and type(router) is FusedTopKRouter
            and router.scoring_func == "softmax" and router.eplb_state is None
            and isinstance(w, torch.Tensor) and w.is_cuda and w.dim() == 2 and w.dtype == torch.bfloat16
            and w.is_contiguous() and w.shape[0] == E_SUPPORTED == router.global_num_experts
            and getattr(gate, "bias", None) is None and getattr(gate, "out_dtype", None) is None
            and getattr(gate, "is_unquantized", True) and not envs.VLLM_BATCH_INVARIANT):
        return None
    # the specialized GateLinear tiers (fp32 logits) are Hopper/Blackwell/ROCm only; be explicit anyway
    for tier in ("allow_ll_bf16_gemm", "allow_fp32_router_gemm", "allow_ll_fp32w_gemm",
                 "allow_bf16x3_router_gemm", "allow_cublas_router_gemm", "allow_rocm_bf16x3_router_gemm"):
        if getattr(gate, tier, False):
            return None
    cfg = runner.moe_config
    top_k = router.top_k
    if not (1 <= top_k <= 16 and top_k & (top_k - 1) == 0
            and runner.routed_input_transform is None and runner.routed_scaling_factor == 1.0
            and not runner.enable_dbo and not runner.do_naive_dispatch_combine
            and getattr(cfg, "pcp_size", 1) == 1 and not getattr(cfg, "is_sequence_parallel", False)
            and runner.expert_map is None and not runner.routed_experts.quant_method.is_monolithic
            and runner._quant_method.topk_indices_dtype in (None, torch.int32)):
        return None
    E, K = w.shape
    st = {"E": E, "top_k": top_k, "renorm": bool(router.renormalize),
          "tiles": {m: _fuse_tiles(runner, E, K, m) for m in range(1, MAX_M + 1)}}
    import logging

    logging.getLogger(__name__).info(
        "moefast on %s: M <= %d routed by moefast (fused with the gate GEMM at M = %s)", runner.layer_name,
        MAX_M, [m for m, t in st["tiles"].items() if t is not None])
    return st


def runner_route(runner, hidden_states: torch.Tensor):
    """Called by MoERunner._forward_impl in place of the gate GEMM + router. Returns (topk_weights, topk_ids) and
    stashes the Marlin alignment, or None for the stock gate + router."""
    st = runner.__dict__.get("_moefast_static", 0)
    if st == 0:
        st = runner.__dict__["_moefast_static"] = _static_ok(runner)
    if st is None:
        return None
    M = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if not (1 <= M <= MAX_M and hidden_states.dtype == torch.bfloat16 and hidden_states.stride(-1) == 1
            and runner.router.capture_fn is None):
        return None
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask

    if is_forward_context_available() and get_forward_context().dp_metadata is not None:
        return None
    pad = get_moe_padding_mask(M)
    if _l2pf is not None:
        _l2pf.tag(runner.gate.weight, "gate")  # [l2pf] the HC mix before this MoE may preload it
    tiles = st["tiles"][M]
    if tiles is not None:
        w, ids, al = route(hidden_states, runner.gate.weight, None, st["top_k"], st["renorm"], pad, tiles)
    else:
        logits, _ = runner.gate(hidden_states)
        if logits.dtype != torch.bfloat16 or logits.dim() != 2 or logits.stride(-1) != 1:
            return None
        w, ids, al = route(None, None, logits, st["top_k"], st["renorm"], pad)
    stash(ids, st["E"], al)
    return w, ids


# ------------------------------------------------------------------------------------------------ [sumadd]
# Marlin's top-k reduction (moe_sum) + the shared-expert add as one launch (QWEN4_MOEFAST_SUMADD=1). The runner arms
# `sumadd_begin()` when it will add shared + routed itself; the Marlin finalizer then stashes the per-route rows
# instead of summing, and the runner's add runs `sumadd_finish()`. Same arithmetic as the two stock ops: fp32 sum in
# route order, round to bf16, add the shared output, round to bf16.
SUMADD = os.environ.get("QWEN4_MOEFAST_SUMADD", "0") == "1"
SUMADD_MAX_M = 32
_sumadd: dict = {"armed": False, "rows": None, "out": None}


@triton.jit
def _moe_sum_add_kernel(r_ptr, s_ptr, o_ptr, K, TOPK: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = r_ptr + (m * TOPK) * K + n
    acc = tl.zeros([BN], dtype=tl.float32)
    for _ in tl.static_range(TOPK):
        acc += tl.load(r).to(tl.float32)
        r += K
    s = tl.load(s_ptr + m * K + n).to(tl.float32)
    tl.store(o_ptr + m * K + n, (s + acc.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16))


def moe_sum_add(rows: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """rows [M, TOPK, K], shared [M, K] (bf16, contiguous) -> shared + bf16(sum over TOPK)."""
    M, topk, K = rows.shape
    out = torch.empty_like(shared)
    _moe_sum_add_kernel[(M, K // 256)](rows, shared, out, K, TOPK=topk, BN=256, num_warps=4)
    return out


def sumadd_begin(ok: bool) -> None:
    _sumadd.update(armed=bool(SUMADD and ok), rows=None, out=None)


def sumadd_stash(rows: torch.Tensor, output: torch.Tensor, expert_map) -> bool:
    """Called where Marlin would reduce over top-k; True = the reduction is deferred to sumadd_finish."""
    if not _sumadd["armed"] or expert_map is not None or rows.dtype != torch.bfloat16 or rows.dim() != 3 \
            or rows.shape[0] > SUMADD_MAX_M or rows.shape[2] % 256 or not rows.is_contiguous():
        return False
    _sumadd.update(armed=False, rows=rows, out=output)
    return True


def sumadd_finish(shared: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    rows, out = _sumadd["rows"], _sumadd["out"]
    _sumadd.update(armed=False, rows=None, out=None)
    if rows is None:
        return shared + routed
    assert out.data_ptr() == routed.data_ptr() and out.shape == routed.shape, "sumadd: unexpected routed output"
    if shared.dtype == torch.bfloat16 and shared.is_contiguous() and shared.shape == routed.shape:
        return moe_sum_add(rows, shared)
    return shared + torch.sum(rows, dim=1).to(shared.dtype)


# ---- [l2pf] GEMM2 weights preloaded from the activation between the two Marlin GEMMs ---------------------------------
@triton.jit(do_not_specialize=["rows", "nblk"])
def _act_mul_pf_kernel(x_ptr, o_ptr, rows, ids_ptr, nblk, w2_ptr, N: tl.constexpr, NP: tl.constexpr, ESZ: tl.constexpr,
                       LO: tl.constexpr, CNT: tl.constexpr, PROGS: tl.constexpr, BL: tl.constexpr):
    """o = bf16(silu(x[:, :N])) * x[:, N:] exactly as vllm::act_and_mul_kernel rounds it. Every CTA also issues L2
    prefetches for its share of bytes [LO, LO + CNT) of each routed expert's packed GEMM2 weight (ids: the alignment's
    expert list, -1 = tail). A hint only: nothing is read from those lines here."""
    pid = tl.program_id(0)
    if CNT > 0:
        ids = tl.load(ids_ptr + tl.arange(0, BL), mask=tl.arange(0, BL) < nblk, other=-1)
        L: tl.constexpr = CNT // 128
        PER: tl.constexpr = L // PROGS  # lines of each expert per CTA
        off = (LO + (pid + tl.arange(0, PER) * PROGS) * 128).to(tl.int64)
        ok = ids >= 0
        # tail entries point at the first routed expert's line again (always valid: block 0 is never -1)
        e = tl.where(ok, ids, tl.load(ids_ptr)).to(tl.int64)
        a = w2_ptr + e[:, None] * ESZ + off[None, :]
        tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.b32 $0, 0;", "=r,l", [a], dtype=tl.int32,
                                  is_pure=False, pack=1)
    R: tl.constexpr = 4
    n = tl.arange(0, N)
    for r0 in range(pid * R, rows, PROGS * R):
        r = r0 + tl.arange(0, R)
        m = r[:, None] < rows
        g = tl.load(x_ptr + r[:, None] * NP + n[None, :], mask=m, other=0.0).to(tl.float32)
        u = tl.load(x_ptr + r[:, None] * NP + N + n[None, :], mask=m, other=0.0).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(o_ptr + r[:, None] * N + n[None, :], (s * u).to(tl.bfloat16), mask=m)


def act_mul_pf(x: torch.Tensor, out: torch.Tensor, expert_ids: torch.Tensor, w2: torch.Tensor, lo: int, cnt: int,
               progs: int = 32) -> None:
    rows, n2 = x.shape
    n = n2 // 2
    esz = w2[0].numel() * w2.element_size()
    assert x.is_contiguous() and out.is_contiguous() and w2.is_contiguous() and n & (n - 1) == 0
    per = min(cnt, esz - lo) // (128 * progs)  # lines per expert and CTA, a power of two
    cnt = (1 << (per.bit_length() - 1)) * 128 * progs if per else 0
    nb = min(expert_ids.numel(), rows)
    _act_mul_pf_kernel[(progs,)](x, out, rows, expert_ids, nb, w2.view(-1).view(torch.int8), N=n, NP=n2, ESZ=esz, LO=lo,
                                 CNT=cnt, PROGS=progs, BL=max(8, triton.next_power_of_2(nb)), num_warps=4)


# QWEN4_L2PF_ACT="from:count" in KB of each routed expert's GEMM2 weight; "0:0" = the Triton activation without the
# preload; empty = stock activation.
_ACT = tuple(int(v) for v in os.environ.get("QWEN4_L2PF_ACT", "").split(":") if v.strip())
_ACT_MAXTOK = int(os.environ.get("QWEN4_L2PF_ACT_MAXTOK", "4"))  # no gain at 8 tokens, slower at 12+
_ACT_PROGS = int(os.environ.get("QWEN4_L2PF_ACT_CTAS", "32"))


def act_pf(activation, func, config, expert_map, out, x, expert_ids, w2, block_size: int) -> bool:
    if not _ACT or x.shape[0] > _ACT_MAXTOK * 8 or expert_map is not None or func is not None or block_size != 8:
        return False
    if activation.name != "SILU" or x.dtype != torch.bfloat16:
        return False
    if config is not None and (config.clamp_limit is not None or config.alpha != 1.0 or config.beta != 0.0
                               or config.activation_situ_beta is not None):
        return False
    if _l2pf is not None:
        _l2pf.once("GEMM2 experts preloaded by the MoE activation")
    act_mul_pf(x, out, expert_ids, w2, _ACT[0] << 10, _ACT[1] << 10, _ACT_PROGS)
    return True
