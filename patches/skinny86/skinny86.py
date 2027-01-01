"""Skinny BF16 GEMM for decode / spec-verify batches on sm_86: out[M, N] = x[M, K] @ w[N, K]^T, M <= 16.

Weight-bandwidth-bound shapes (M = 1..16 tokens) where cuBLAS picks 16x16 wmma or split-K kernels that reach
only 250-750 GB/s on an RTX 3090. fp32 accumulation. Split-K partials go to an fp32 workspace; the last CTA of
each output tile (per-tile arrival counter, acq_rel atomics) sums them in split order s = 0..S-1, writes the
output and resets its counter, so there is no second kernel and the result is deterministic and identical to a
separate fixed-order reduction (`fused=False`, kept for CUDA-graph capture before `init()` ran).
Per-(N, K, M) launch configs come from a tuning table (`PLANS`, produced by tune_skinny86.py on this GPU);
shapes/token counts without a plan fall back to F.linear.
"""
import json
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    import l2pf as _PF  # [l2pf] L2 preload hints (QWEN4_L2PF)
except ImportError:
    _PF = None


@triton.jit
def _skinny_kernel(x_ptr, w_ptr, s_ptr, o_ptr, p_ptr, c_ptr, M, N, K, sxm, swn, som,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
                   EVEN_K: tl.constexpr, FUSED: tl.constexpr, W8: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k_per = tl.cdiv(K, SPLIT_K * BK) * BK
    k_lo = pid_k * k_per
    k_hi = tl.minimum(k_lo + k_per, K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    m_mask = rm[:, None] < M
    n_mask = rn[:, None] < N
    for k0 in range(k_lo, k_hi, BK):
        kk = k0 + rk
        if EVEN_K:
            x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=m_mask, other=0.0)
            w = tl.load(w_ptr + rn[:, None] * swn + kk[None, :], mask=n_mask, other=0.0,
                        eviction_policy="evict_first")
        else:
            km = kk[None, :] < k_hi
            x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=m_mask & km, other=0.0)
            w = tl.load(w_ptr + rn[:, None] * swn + kk[None, :], mask=n_mask & km, other=0.0,
                        eviction_policy="evict_first")
        if W8:  # int8 weights, per-output-channel fp32 scale applied once to the final fp32 sum
            w = w.to(tl.bfloat16)  # |q| <= 127 is exact in bf16
        acc = tl.dot(x, tl.trans(w), acc)
    omask = m_mask & (rn[None, :] < N)
    if W8:
        sc = tl.load(s_ptr + rn, mask=rn < N, other=0.0)[None, :]
    else:
        sc = 1.0
    if SPLIT_K == 1:
        tl.store(o_ptr + rm[:, None] * som + rn[None, :], (acc * sc).to(o_ptr.dtype.element_ty), mask=omask)
    else:
        tl.store(p_ptr + (pid_k * M + rm[:, None]) * N + rn[None, :], acc, mask=omask)
        if FUSED:
            tl.debug_barrier()  # every thread's partial is stored before this CTA arrives
            arrived = tl.atomic_add(c_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
            if arrived == SPLIT_K - 1:  # last CTA of this tile: fixed-order sum, then reset the counter
                tot = tl.zeros((BM, BN), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    tot += tl.load(p_ptr + (s * M + rm[:, None]) * N + rn[None, :], mask=omask, other=0.0,
                                   cache_modifier=".cg")
                tl.store(o_ptr + rm[:, None] * som + rn[None, :], (tot * sc).to(o_ptr.dtype.element_ty),
                         mask=omask)
                tl.atomic_xchg(c_ptr + pid_n, 0, sem="relaxed", scope="gpu")


@triton.jit
def _reduce_kernel(p_ptr, s_ptr, o_ptr, M, N, som, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr,
                   W8: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(p_ptr + s * M * N + idx, mask=mask, other=0.0)
    if W8:
        acc = acc * tl.load(s_ptr + idx % N, mask=mask, other=0.0)
    tl.store(o_ptr + (idx // N) * som + idx % N, acc.to(o_ptr.dtype.element_ty), mask=mask)


_COUNTERS: dict = {}
_MAX_TILES = 1 << 14


def _counters(device: torch.device) -> torch.Tensor:
    """Per-(device, stream) arrival counters, zero between calls (each fused call's last CTAs reset theirs).
    Keyed by stream so GEMMs on concurrent streams (e.g. a shared-expert side stream) never share counters.
    If first needed during CUDA-graph capture, the zero-fill is captured too and simply re-runs on replay."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    cnt = _COUNTERS.get(key)
    if cnt is None:
        cnt = _COUNTERS[key] = torch.zeros(_MAX_TILES, dtype=torch.int32, device=device)
    return cnt


def skinny_gemm(x: torch.Tensor, w: torch.Tensor, cfg, fused: bool = True,
                scale: torch.Tensor | None = None) -> torch.Tensor:
    """cfg = (BN, BK, SPLIT_K, num_warps, num_stages); fused=False uses a separate reduction kernel.
    With `scale` (fp32 [N]), `w` is int8 [N, K] and out = (x @ w^T) * scale."""
    bn, bk, sk, nw, ns = cfg
    m, k = x.shape
    if _PF is not None and _PF.SPEC:
        _PF.saw(w)
    n = w.shape[0]
    w8 = scale is not None
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    part = torch.empty((sk, m, n), dtype=torch.float32, device=x.device) if sk > 1 else out
    fused = fused and sk > 1 and triton.cdiv(n, bn) <= _MAX_TILES
    cnt = _counters(x.device) if fused else out
    grid = (triton.cdiv(n, bn), sk)
    _skinny_kernel[grid](x, w, scale if w8 else out, out, part, cnt, m, n, k, x.stride(0), w.stride(0),
                         out.stride(0), BM=16, BN=bn, BK=bk, SPLIT_K=sk, EVEN_K=(k % (sk * bk) == 0),
                         FUSED=fused, W8=w8, num_warps=nw, num_stages=ns)
    if sk > 1 and not fused:
        blk = 1024
        _reduce_kernel[(triton.cdiv(m * n, blk),)](part, scale if w8 else out, out, m, n, out.stride(0),
                                                    SPLIT_K=sk, BLOCK=blk, W8=w8, num_warps=4)
    return out


def _load_plans(path):
    plans = {}
    if os.path.exists(path):
        for key, per_m in json.load(open(path)).items():
            n, k = map(int, key.split("x"))
            # null = cuBLAS (or, for W8, the fallback kernel) was at least as fast at this token count
            plans[(n, k)] = {int(m): (tuple(c) if c else None) for m, c in per_m.items()}
    return plans


# ---- plan table: {(N, K): {M: cfg}} ------------------------------------------------------------------------
_DIR = os.path.dirname(os.path.abspath(__file__))
PLANS: dict = _load_plans(os.environ.get("SKINNY86_PLANS", os.path.join(_DIR, "plans_sm86.json")))
PLANS_W8: dict = _load_plans(os.environ.get("SKINNY86_PLANS_W8", os.path.join(_DIR, "plans_w8_sm86.json")))


def plan_for(n: int, k: int, m: int, plans: dict | None = None):
    """Config tuned for the smallest token count >= m (BM is fixed at 16, so any tuned config is valid
    for every m <= 16; rounding up keeps split-K/BN choices sized for at least this many rows)."""
    p = (PLANS if plans is None else plans).get((n, k))
    if p is None:
        return None
    for tm in sorted(p):
        if tm >= m:
            return p[tm]
    return None


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2 and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.stride(1) == 1 \
            and w.is_contiguous():
        cfg = plan_for(w.shape[0], w.shape[1], x.shape[0])
        if cfg is not None:
            return skinny_gemm(x, w, cfg)
    return F.linear(x, w)
