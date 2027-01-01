"""[headscreen] Target lm_head without reading all of it: an int8 copy scores every token, a proven error
bound picks the tokens that could still be among the K_MAX best, and only those are scored from the bf16 rows.

For vocabulary row w, its stored copy q and a hidden state h (all as real numbers):
    w.h <= q.h + |w - q| |h|                                                 (Cauchy-Schwarz)
    exact(w, h) <= w.h + RHO |w| |h|,   screen(q, h) >= q.h - RHO |q| |h|    (fp32 accumulation of 2048 products)
so  lb <= exact(w, h) <= ub  with  lb, ub := screen(q, h) -+ r |h|,  r = |w - q| + RHO (|w| + |q|), inflated by 1.001 for the
rounding of r, |h|, lb and ub themselves. exact() is rounded to bf16 at the end; rounding is monotone, so bf16(lb) <=
bf16(exact) <= bf16(ub). tau is the k-th largest bf16(lb) among the best tokens of 256 groups (k different tokens), hence
a lower bound on the k-th largest of all exact values. A token with bf16(ub) < tau is therefore not among the k best and not
tied with the k-th. Every other token ("survivor") is scored exactly. There is no separate fallback: if the bound is loose, the survivor list grows up to the whole shard and the
rescoring kernel is the full head.

RHO = (K + 2) 2^-23: products of two bf16 numbers are exact in fp32, and a sum of n terms in any order is off by at most
(n - 1) u sum|terms| <= (n - 1) u |w||h|, with u = 2^-23 even if every addition truncates; + 2 for the scale factor. The one
assumption is that the tensor cores (mma bf16 -> fp32) round each addition at least that well, which NVIDIA does not document;
test_headscreen.py measures the real errors, which are far smaller.

exact() is one code path (_tile) in the rescoring kernel and in the full head (_full_kernel), with the same tile shape, so a
token's value has the same bits in both, whatever else is in the batch.
"""
import functools
import os

import torch

from vllm.triton_utils import tl, triton

K_MAX = 24      # tokens kept per shard and row: greedy and top_k up to K_MAX minus the tokens a min_tokens rule masks
BN, BK = 64, 256    # tile of the exact kernels (_tile): part of the definition of a logit, keep them equal everywhere
NW, NS = 4, 2
SBN, SBK = 128, 128  # tile of the screen: speed only
MAX_M = 64
RHO = 2050 * 2.0 ** -23


@triton.jit
def _tile(x_ptr, w_ptr, rows, row_mask, M, m0, K, sxm, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """fp32 [BM, BN] = x[m0:m0+BM] @ w[rows].T, K accumulated in steps of BK. The only definition of an exact logit."""
    rm = m0 + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :], mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_ptr + rows[:, None] * K + (k0 + rk)[None, :], mask=row_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    return acc


@triton.jit
def _full_kernel(x_ptr, w_ptr, o_ptr, M, N, K, sxm, som, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rn = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    rm = tl.arange(0, BM)
    acc = _tile(x_ptr, w_ptr, rn, rn < N, M, 0, K, sxm, BM, BN, BK)
    tl.store(o_ptr + rm[:, None] * som + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _screen8_kernel(x_ptr, q_ptr, s_ptr, r_ptr, ub_ptr, tv_ptr, M, N, K, sxm, n_tiles, BM: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr):
    """ub[m, n] and, per tile of BN tokens, the largest lb"""
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, BK)
    mm = rm < M
    nm = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    sq = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :], mask=mm[:, None], other=0.0)
        q = tl.load(q_ptr + rn[:, None] * K + (k0 + rk)[None, :], mask=nm[:, None], other=0, eviction_policy="evict_first")
        acc = tl.dot(x, tl.trans(q.to(tl.bfloat16)), acc)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, axis=1)
    a = acc * tl.load(s_ptr + rn, mask=nm, other=0.0)[None, :]
    b = tl.load(r_ptr + rn, mask=nm, other=0.0)[None, :] * tl.sqrt(sq + 1e-30)[:, None]  # 1e-30: more than underflow can lose
    tl.store(ub_ptr + rm[:, None] * N + rn[None, :], a + b, mask=mm[:, None] & nm[None, :])
    tl.store(tv_ptr + rm * n_tiles + pid, tl.max(tl.where(nm[None, :], a - b, float("-inf")), axis=1), mask=mm)


@triton.jit
def _okey(v):
    """int64 key whose ascending order is the descending order of the fp32 value v (-0 == +0)"""
    v = tl.where(v == 0.0, 0.0, v)
    b = v.to(tl.int32, bitcast=True)
    b = tl.where(b < 0, b ^ 0x7FFFFFFF, b)
    return -(b.to(tl.int64))


@triton.jit
def _tau_kernel(tv_ptr, k_ptr, tau_ptr, n_tiles, GROUPS: tl.constexpr, PER: tl.constexpr):
    """row m: tau = the k-th largest bf16(lb) among the best of GROUPS groups of PER tiles"""
    m = tl.program_id(0)
    g = tl.arange(0, GROUPS)
    t = g[:, None] * PER + tl.arange(0, PER)[None, :]
    v = tl.max(tl.load(tv_ptr + m * n_tiles + t, mask=t < n_tiles, other=float("-inf")), axis=1)
    key = tl.sort(_okey(v.to(tl.bfloat16).to(tl.float32)))
    b = (-tl.sum(tl.where(g == tl.load(k_ptr + m) - 1, key, 0), axis=0)).to(tl.int32)
    b = tl.where(b < 0, b ^ 0x7FFFFFFF, b)
    tl.store(tau_ptr + m, b.to(tl.float32, bitcast=True))


@triton.jit
def _filter_kernel(ub_ptr, tau_ptr, list_ptr, cnt_ptr, M, N, BLOCK: tl.constexpr):
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nm = n < N
    keep = tl.zeros((BLOCK,), dtype=tl.int1)
    for m in range(0, M):
        ub = tl.load(ub_ptr + m * N + n, mask=nm, other=float("-inf"))
        tau = tl.load(tau_ptr + m)
        keep = keep | ~(ub.to(tl.bfloat16).to(tl.float32) < tau)  # NaN survives
    keep = keep & nm
    k = keep.to(tl.int32)
    c = tl.sum(k, axis=0)
    if c > 0:
        at = tl.atomic_add(cnt_ptr, c, sem="relaxed", scope="gpu")
        pos = tl.cumsum(k, axis=0) - 1
        tl.store(list_ptr + at + pos, n, mask=keep)


@triton.jit
def _rescore_kernel(x_ptr, w_ptr, list_ptr, cnt_ptr, rv_ptr, M, N, K, sxm, BM: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr):
    """rv[m, j] = exact value of survivor j, as fp32"""
    cnt = tl.load(cnt_ptr)
    NP = tl.num_programs(0)
    rm = tl.arange(0, BM)
    for p0 in range(tl.program_id(0), cnt, NP * BN):  # dealt out like cards: a short list still uses every CTA
        at = p0 + tl.arange(0, BN) * NP
        am = at < cnt
        ids = tl.load(list_ptr + at, mask=am, other=0)
        acc = _tile(x_ptr, w_ptr, ids.to(tl.int64), am, M, 0, K, sxm, BM, BN, BK).to(tl.bfloat16).to(tl.float32)
        tl.store(rv_ptr + rm[:, None] * N + at[None, :], acc, mask=(rm[:, None] < M) & am[None, :])


@triton.jit
def _select_kernel(rv_ptr, list_ptr, cnt_ptr, k_ptr, out_ptr, N, n_slots, off, KM: tl.constexpr, BLOCK: tl.constexpr):
    """row m: its k best by (value descending, id ascending) -> out[m, j] = (fp32 bits of the value, global id + 1);
    0 = empty slot"""
    m = tl.program_id(0)
    cnt = tl.load(cnt_ptr)
    kth = tl.load(k_ptr + m)
    j = tl.arange(0, BLOCK)
    INF: tl.constexpr = 0x7FFFFFFFFFFFFFFF
    best = tl.full((BLOCK,), INF, tl.int64)
    for p0 in range(0, cnt, BLOCK - KM):  # the first KM slots carry the best so far
        src = p0 + j - KM
        sm = (j >= KM) & (src < cnt)
        v = tl.load(rv_ptr + m * N + src, mask=sm, other=0.0)
        i = tl.load(list_ptr + src, mask=sm, other=0)
        key = tl.where(sm, (_okey(v) << 20) | i.to(tl.int64), INF)
        best = tl.sort(tl.where(j < KM, best, key))
    ok = (j < kth) & (best != INF)
    b = (-(best >> 20)).to(tl.int32)
    b = tl.where(b < 0, b ^ 0x7FFFFFFF, b)
    gid = (best & 0xFFFFF).to(tl.int32) + off + 1
    mine = out_ptr + m * n_slots * 2
    w = j < n_slots
    tl.store(mine + j * 2, tl.where(ok, b, 0), mask=w)
    tl.store(mine + j * 2 + 1, tl.where(ok, gid, 0), mask=w)


@triton.jit
def _scatter_kernel(c_ptr, o_ptr, M, V, som, n_slots, BLOCK: tl.constexpr, NE: tl.constexpr):
    """logits row m = -inf everywhere except the gathered (value, id) pairs"""
    m = tl.program_id(0)
    lo = tl.program_id(1) * BLOCK
    n = lo + tl.arange(0, BLOCK)
    tl.store(o_ptr + m * som + n, tl.full((BLOCK,), float("-inf"), tl.bfloat16), mask=n < V)
    tl.debug_barrier()
    e = tl.arange(0, NE)
    em = e < 2 * n_slots
    at = c_ptr + (((e // n_slots) * M + m) * n_slots + e % n_slots) * 2
    b = tl.load(at, mask=em, other=0)
    i = tl.load(at + 1, mask=em, other=0) - 1
    tl.store(o_ptr + m * som + i, b.to(tl.float32, bitcast=True).to(tl.bfloat16),
             mask=em & (i >= lo) & (i < lo + BLOCK) & (i < V))


# ------------------------------------------------------------------------------------------------------------------
def _bm(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64


def full_head(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """bf16 [M, N] = x @ w.T with the same bits per element as the rescoring path"""
    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    for a in range(0, m, MAX_M):
        b = min(a + MAX_M, m)
        _full_kernel[(triton.cdiv(n, BN),)](x[a:b], w, out[a:b], b - a, n, k, x.stride(0), out.stride(0), BM=_bm(b - a), BN=BN,
                                            BK=BK, num_warps=NW, num_stages=NS)
    return out


def _radius(w: torch.Tensor, qf: torch.Tensor) -> torch.Tensor:
    w, qf = w.double(), qf.double()
    return ((w - qf).norm(dim=1) + RHO * (w.norm(dim=1) + qf.norm(dim=1))) * 1.001


class Screen:
    """int8 copy of this rank's bf16 rows w (w itself is kept, not copied), one scale per row."""

    def __init__(self, w: torch.Tensor, offset: int = 0):
        n, k = w.shape
        assert w.dtype == torch.bfloat16 and w.is_contiguous() and k % BK == 0 and k % SBK == 0 and n >= 256 * SBN and n < 1 << 20
        self.w, self.offset = w, offset
        d = w.device
        self.r = torch.empty(n, dtype=torch.float32, device=d)
        self.q = torch.empty((n, k), dtype=torch.int8, device=d)
        self.s = torch.empty(n, dtype=torch.float32, device=d)
        for a in range(0, n, 2048):
            self._quant(a, min(n, a + 2048))
        self.n_tiles = triton.cdiv(n, SBN)
        self.survivors = None  # int32 [1] on the GPU: rows rescored by the last call (tests, statistics)

    def _quant(self, a, b):
        w = self.w[a:b].float()
        s = (w.abs().amax(1) / 127).clamp_min(1e-12)
        q = (w / s[:, None]).round().clamp(-127, 127)
        self.q[a:b], self.s[a:b] = q.to(torch.int8), s
        self.r[a:b] = _radius(w, q.double() * s[:, None].double()).float()

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values() if torch.is_tensor(t)) - self.w.numel() * 2

    def local_topk(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """x bf16 [M <= 64, K], k int32 [M] in 1..K_MAX -> int32 [M, K_MAX, 2] (see _select_kernel)"""
        (m, kd), n, w = x.shape, self.w.shape[0], self.w
        sx, bm, nt, d = x.stride(0), _bm(m), self.n_tiles, x.device
        ub, tv = torch.empty((m, n), dtype=torch.float32, device=d), torch.empty((m, nt), dtype=torch.float32, device=d)
        tau, ids = torch.empty(m, dtype=torch.float32, device=d), torch.empty(n, dtype=torch.int32, device=d)
        _screen8_kernel[(nt,)](x, self.q, self.s, self.r, ub, tv, m, n, kd, sx, nt, BM=bm, BN=SBN, BK=SBK, num_warps=NW, num_stages=NS)
        _tau_kernel[(m,)](tv, k, tau, nt, GROUPS=256, PER=max(1, triton.next_power_of_2(triton.cdiv(nt, 256))), num_warps=4)
        cnt = torch.zeros(1, dtype=torch.int32, device=d)
        _filter_kernel[(triton.cdiv(n, 512),)](ub, tau, ids, cnt, m, n, BLOCK=512, num_warps=4)
        # the filter is done with ub, so the exact values can reuse it
        _rescore_kernel[(_programs(x.device),)](x, w, ids, cnt, ub, m, n, kd, sx, BM=bm, BN=BN, BK=BK, num_warps=NW, num_stages=NS)
        out = torch.empty((m, K_MAX, 2), dtype=torch.int32, device=d)
        _select_kernel[(m,)](ub, ids, cnt, k, out, n, K_MAX, self.offset, KM=32, BLOCK=256, num_warps=4)
        self.survivors = cnt
        return out


def best_keys(logits: torch.Tensor, k: int) -> torch.Tensor:
    """int64 keys of the k best logits per row by (value descending, id ascending); tests only"""
    f = logits.float()
    f = torch.where(f == 0, torch.zeros_like(f), f)
    b = f.view(torch.int32)
    b = torch.where(b < 0, b ^ 0x7FFFFFFF, b).long()
    return ((b << 20) - torch.arange(f.shape[1], device=f.device)).topk(k, dim=1).values


@functools.cache
def _programs(dev) -> int:
    return 3 * torch.cuda.get_device_properties(dev).multi_processor_count


def scatter(c: torch.Tensor, v: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """gathered int32 [2, M, K_MAX, 2] -> bf16 logits [M, v], -inf where a token was not kept"""
    m = c.shape[1]
    if out is None:
        out = torch.empty((m, v), dtype=torch.bfloat16, device=c.device)
    _scatter_kernel[(m, triton.cdiv(v, 8192))](c, out, m, v, out.stride(0), K_MAX, BLOCK=8192,
                                               NE=triton.next_power_of_2(2 * K_MAX), num_warps=4)
    return out


# ---- vLLM side -----------------------------------------------------------------------------------------------------
CHECK = os.environ.get("QWEN4_HEADSCREEN_CHECK", "0") == "1"  # test only: every screened call also runs the full head, see Head._check


class _Ctx:
    k = None        # int32 [logit rows] while a fully covered batch is being sampled, else None
    printed = 0
    k_req = None    # UvaBackedTensor int32 [max_num_reqs]: tokens a request's sampler can look at, 0 = all of them


def _uncovered(p) -> list[str]:
    """The parameters of a request that need more than its best tokens. Anything not known to be harmless is listed."""
    # p.watermarking is True on every request of this server; only GPUWatermarkSampler reads it, and sample() below refuses
    # any sampler but the plain one
    bad = {"logprobs": p.logprobs is not None, "logprob_token_ids": p.logprob_token_ids,
           "structured_outputs": p.structured_outputs is not None, "logit_bias": p.logit_bias,
           "allowed_token_ids": p.allowed_token_ids, "bad_words": p.bad_words or p.bad_words_token_ids,
           "thinking_token_budget": p.thinking_token_budget is not None, "presence_penalty": p.presence_penalty != 0.0,
           "frequency_penalty": p.frequency_penalty != 0.0, "repetition_penalty": p.repetition_penalty != 1.0,
           "extra_args": set(p.extra_args or ()) - {"trace"}}
    return [k for k, v in bad.items() if v]


def _covered_k(p) -> int:
    """How many of the best tokens per shard are enough for this request's sampler to return exactly what it returns on the
    full logits; 0 = not covered."""
    if _uncovered(p):
        return 0
    if p.temperature == 0.0:
        k = 1       # argmax; ties go to the lowest id, which is kept
    elif p.top_k > 0:
        k = p.top_k  # top_p and min_p only drop tokens from these; min_p needs the maximum, top_p the sum over these
    else:
        return 0    # the normalizer runs over the whole vocabulary
    if p.min_tokens > 0:
        k += len(p.all_stop_token_ids)  # masked while the output is short: the next best ones move up
    return k if k <= K_MAX else 0


def install() -> None:
    """Wraps Sampler.add_request / apply_staged_writes and GPUModelRunner.sample, which know what compute_logits cannot."""
    from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    if getattr(GPUModelRunner.sample, "_headscreen", False):
        return
    add0, staged0, sample0 = Sampler.add_request, Sampler.apply_staged_writes, GPUModelRunner.sample

    def add_request(self, req_idx, sampling_params):
        if _Ctx.k_req is None:
            _Ctx.k_req = UvaBackedTensor(len(self.needs_logits_processing), dtype=torch.int32)
            _Ctx.k_req.np.fill(0)
        k = _Ctx.k_req.np[req_idx] = _covered_k(sampling_params)
        if CHECK and _Ctx.printed < 60:
            _Ctx.printed += 1
            p = sampling_params
            print(f"[headscreen check] request k={k} uncovered {_uncovered(p)} temperature {p.temperature} top_k {p.top_k} "
                  f"min_tokens {p.min_tokens} stop ids {len(p.all_stop_token_ids)} extra {list(p.extra_args or ())}", flush=True)
        return add0(self, req_idx, sampling_params)

    def apply_staged_writes(self):
        if _Ctx.k_req is not None:
            _Ctx.k_req.copy_to_uva()
        return staged0(self)

    def sample(self, hidden_states, input_batch, grammar_output):
        s, rs = self.sampler, self.rejection_sampler
        _Ctx.k = None
        if (_Ctx.k_req is not None and type(s) is Sampler and len(s.logits_processors) == 3 and not s.compute_nans
                and not s.return_sampling_mask and self.batch_sharder is None and self.masked_token_ids is None
                and (rs is None or (rs.fly_window_size == 0 and not rs.enable_adaptive_verification and rs.watermark_key is None))
                and (grammar_output is None or not grammar_output.structured_output_request_ids)
                and len(input_batch.idx_mapping_np) and bool((_Ctx.k_req.np[input_batch.idx_mapping_np] > 0).all())):
            _Ctx.k = _Ctx.k_req.gpu[input_batch.expanded_idx_mapping]
        elif CHECK and _Ctx.printed < 60:
            _Ctx.printed += 1
            print(f"[headscreen check] full head for k {_Ctx.k_req.np[input_batch.idx_mapping_np].tolist() if _Ctx.k_req else None} "
                  f"processors {len(s.logits_processors)} grammar {grammar_output is not None and grammar_output.structured_output_request_ids}",
                  flush=True)
        try:
            return sample0(self, hidden_states, input_batch, grammar_output)
        finally:
            _Ctx.k = None

    sample._headscreen = True
    Sampler.add_request, Sampler.apply_staged_writes, GPUModelRunner.sample = add_request, apply_staged_writes, sample


class Head:
    """Owned by the target model; built at the first compute_logits (memory profiling), so its copy is counted before the KV
    pool is sized."""

    def __init__(self, weight: torch.Tensor, vocab: int):
        from vllm.distributed.parallel_state import get_tp_group

        g = get_tp_group()
        self.har = getattr(g.device_communicator, "host_ar", None)
        assert g.world_size == 2 and self.har is not None, "headscreen needs TP2 and the hostar_ce/hostll overlays"
        self.vocab = vocab
        self.screen = Screen(weight, offset=g.rank_in_group * weight.shape[0])
        for m in (1, 17, 33):  # compile every variant now
            x = torch.zeros((m, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
            x[:, 0] = 1
            c = self.screen.local_topk(x, torch.ones(m, dtype=torch.int32, device=x.device))
            scatter(torch.stack([c, c]), vocab)
            full_head(x, weight[:BN])
        self.calls = {"screened": 0, "full head": 0, "rows": 0}
        self.bad = torch.zeros(1, dtype=torch.int64, device=weight.device)
        self.most = torch.zeros(1, dtype=torch.int32, device=weight.device)
        install()

    def _check(self, h, k, out) -> None:
        """counts rows whose k best (value, id) pairs per shard differ from the full head's; prints every 200 calls"""
        if out is None:
            self.calls["full head"] += 1
        else:
            from vllm.distributed import tensor_model_parallel_all_gather

            full = tensor_model_parallel_all_gather(full_head(h.contiguous(), self.screen.w))[:, : self.vocab]
            m = torch.arange(K_MAX, device=h.device)[None] < k[:, None]
            self.bad += ((best_keys(out, K_MAX) != best_keys(full, K_MAX)) & m).any(1).sum()
            self.most = torch.maximum(self.most, self.screen.survivors)
            self.calls["screened"] += 1
            self.calls["rows"] += h.shape[0]
        if sum(v for c, v in self.calls.items() if c != "rows") % 200 == 0:
            print(f"[headscreen check] calls {self.calls} WRONG ROWS {self.bad.item()} most survivors {self.most.item()}", flush=True)

    def logits(self, h: torch.Tensor) -> torch.Tensor | None:
        k = _Ctx.k
        if k is None or h.dim() != 2 or not 1 <= h.shape[0] <= MAX_M or k.shape[0] != h.shape[0]:
            if CHECK:
                if k is not None and _Ctx.printed < 60:
                    _Ctx.printed += 1
                    print(f"[headscreen check] shape: {tuple(h.shape)} hidden rows, {tuple(k.shape)} k", flush=True)
                self._check(h, None, None)
            return None
        c = self.screen.local_topk(h.contiguous(), k)
        out = scatter(self.har.all_gather(c[None]), self.vocab)
        if CHECK:
            self._check(h, k, out)
        return out
