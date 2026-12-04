"""Phase 2 feasibility probe (notes/moefast.md): can a Triton small-M int4-g32 GEMV read Marlin's repacked expert
weights in place, and how fast?

1. layout: ops.gptq_marlin_moe_repack + marlin_moe_permute_scales (what vLLM's int_wna16 oracle runs at load)
   decoded with a closed-form index map (a static bit permutation of (k, n) inside 16 x 64 tiles) == original.
2. a prototype gate_up GEMV that reads that layout directly (fp32 dequant (q - 8) * s, fp32 accumulate,
   deterministic split-K partials), checked against an fp64 reference and against Marlin, timed in a CUDA graph
   on decode-like routing (distinct experts of M = 3 / 8 / 16 tokens) next to Marlin's gate_up GEMM.
usage: python3 /k/phase2_probe.py   (vLLM image, 1 GPU)
"""
import json
import sys

import torch
import triton
import triton.language as tl

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace, marlin_moe_permute_scales)
from vllm.scalar_type import scalar_types

dev = "cuda"
K, NI = 2048, 256  # hidden, intermediate per TP rank (moe_intermediate_size 512 / TP 2)
N13 = 2 * NI


def out(**kw):
    print(json.dumps(kw), flush=True)


# ------------------------------------------------------------------ 1. layout
def decode_index(K_, N_):
    """For marlin int4 [K/16, 2N] int32 words: (k, n) of every nibble, as [K/16, 2N, 8] index tensors."""
    kt = torch.arange(K_ // 16, device=dev)[:, None, None]
    w = torch.arange(2 * N_, device=dev)[None, :, None]
    nu = torch.arange(8, device=dev)[None, None, :]
    s, wl = w // 128, w % 128
    i, j = wl // 4, wl % 4
    t, col = i % 4, i // 4
    q = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=dev)[nu]  # interleave: nibble nu holds perm1 entry q
    block, ridx = q // 4, q % 4
    row = 2 * t + (ridx % 2) + 8 * (ridx // 2)
    return kt * 16 + row, (4 * s + j) * 16 + col + 8 * block


torch.manual_seed(0)
E2 = 3
q = torch.randint(0, 16, (E2, K, N13), device=dev, dtype=torch.int32)
gptq = torch.zeros(E2, K // 8, N13, dtype=torch.int32, device=dev)
for b in range(8):
    gptq |= q[:, b::8, :] << (4 * b)
mq = ops.gptq_marlin_moe_repack(gptq, K, N13, 4)
kk, nn = decode_index(K, N13)
nib = torch.stack([(mq >> (4 * b)) & 15 for b in range(8)], dim=-1)  # [E, K/16, 2N, 8]
rec = torch.empty_like(q)
rec[:, kk.expand_as(nib[0]).reshape(-1), nn.expand_as(nib[0]).reshape(-1)] = nib.reshape(E2, -1)
s = torch.rand(E2, K // 32, N13, device=dev).to(torch.bfloat16)
ms = marlin_moe_permute_scales(s, size_k=K, size_n=N13, group_size=32)
n = torch.arange(N13, device=dev)
spos = (n // 64) * 64 + (n % 8) * 8 + (n % 64) // 8  # stored position of original column n
out(test="layout: closed-form decode of gptq_marlin_moe_repack output", weights_equal=torch.equal(rec, q),
    scales_equal=torch.equal(ms[:, :, spos], s), words_shape=list(mq.shape))


# ------------------------------------------------------------------ 2. prototype gate_up GEMV on Marlin layout
@triton.jit
def _w4_gemv(x_ptr, w_ptr, s_ptr, part_ptr, exp_ptr, rows_ptr, K, NW: tl.constexpr, NSC: tl.constexpr,
             BMR: tl.constexpr, KT_PER: tl.constexpr):
    u = tl.program_id(0)
    sidx = tl.program_id(1)
    ks = tl.program_id(2)
    e = tl.load(exp_ptr + u).to(tl.int64)
    rr = tl.arange(0, BMR)
    rows = tl.load(rows_ptr + u * BMR + rr)
    rok = rows >= 0
    rows = tl.where(rok, rows, 0)
    i = tl.arange(0, 32)[:, None]
    j = tl.arange(0, 4)[None, :]
    t = i % 4
    col = i // 4
    widx = i * 4 + j  # [32, 4] words of one 16 x 64 strip row
    acc0 = tl.zeros([BMR, 32, 4], tl.float32)  # n block 0 (col), block 1 (col + 8)
    acc1 = tl.zeros([BMR, 32, 4], tl.float32)
    wbase = w_ptr + e * (K // 16) * NW + sidx * 128
    sbase = s_ptr + e * (K // 32) * NSC + sidx * 64 + col * 8 + 2 * j
    xrow = x_ptr + rows[:, None, None] * K
    for kt in range(ks * KT_PER, ks * KT_PER + KT_PER):
        wv = tl.load(wbase + kt * NW + widx, eviction_policy="evict_first")
        sc0 = tl.load(sbase + (kt // 2) * NSC).to(tl.float32)
        sc1 = tl.load(sbase + (kt // 2) * NSC + 1).to(tl.float32)
        k0 = kt * 16 + 2 * t[None, :, :]  # [1, 32, 1]
        xa = tl.load(xrow + k0, mask=rok[:, None, None], other=0.0).to(tl.float32)       # row 2t
        xb = tl.load(xrow + k0 + 1, mask=rok[:, None, None], other=0.0).to(tl.float32)   # row 2t + 1
        xc = tl.load(xrow + k0 + 8, mask=rok[:, None, None], other=0.0).to(tl.float32)   # row 2t + 8
        xd = tl.load(xrow + k0 + 9, mask=rok[:, None, None], other=0.0).to(tl.float32)   # row 2t + 9
        # nibble nu -> (block, row): 0:(0,2t) 1:(0,2t+8) 2:(1,2t) 3:(1,2t+8) 4:(0,2t+1) 5:(0,2t+9) 6:(1,2t+1) 7:(1,2t+9)
        acc0 += (((wv >> 0) & 15) - 8).to(tl.float32)[None] * sc0[None] * xa
        acc0 += (((wv >> 4) & 15) - 8).to(tl.float32)[None] * sc0[None] * xc
        acc1 += (((wv >> 8) & 15) - 8).to(tl.float32)[None] * sc1[None] * xa
        acc1 += (((wv >> 12) & 15) - 8).to(tl.float32)[None] * sc1[None] * xc
        acc0 += (((wv >> 16) & 15) - 8).to(tl.float32)[None] * sc0[None] * xb
        acc0 += (((wv >> 20) & 15) - 8).to(tl.float32)[None] * sc0[None] * xd
        acc1 += (((wv >> 24) & 15) - 8).to(tl.float32)[None] * sc1[None] * xb
        acc1 += (((wv >> 28) & 15) - 8).to(tl.float32)[None] * sc1[None] * xd
    r0 = tl.sum(tl.reshape(acc0, [BMR, 8, 4, 4]), axis=2)  # sum over t -> [BMR, col, j]
    r1 = tl.sum(tl.reshape(acc1, [BMR, 8, 4, 4]), axis=2)
    c8 = tl.arange(0, 8)[None, :, None]
    j4 = tl.arange(0, 4)[None, None, :]
    nbase = sidx * 64 + j4 * 16 + c8
    pbase = part_ptr + ((ks * tl.num_programs(0) + u) * BMR + rr[:, None, None]) * NSC
    tl.store(pbase + nbase, r0)
    tl.store(pbase + nbase + 8, r1)


def w4_gemv(x, w, s, experts, rows, split, bmr):
    U = experts.numel()
    part = torch.empty(split, U, bmr, N13, dtype=torch.float32, device=dev)
    _w4_gemv[(U, N13 // 64, split)](x, w, s, part, experts, rows, K, NW=2 * N13, NSC=N13, BMR=bmr,
                                     KT_PER=K // 16 // split, num_warps=4)
    return part


def graph_us(fn, reps=50):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / reps * 1000)
    return best


E = 256
qw = torch.randint(-2**31, 2**31 - 1, (E, K // 16, 2 * N13), dtype=torch.int32, device=dev)
sc = (torch.rand(E, K // 32, N13, device=dev) * 0.02 + 0.005).to(torch.bfloat16)
kk, nn = decode_index(K, N13)
ws = get_marlin_workspace(torch.device(dev))
for M in (3, 8, 16):
    x = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:8] for _ in range(M)]).to(torch.int32)
    ex = torch.unique(ids)
    bmr = max(2, triton.next_power_of_2(M))
    rows = torch.full((ex.numel(), bmr), -1, dtype=torch.int32, device=dev)
    for u, e in enumerate(ex.tolist()):
        tok = (ids == e).any(dim=1).nonzero().flatten()
        rows[u, : tok.numel()] = tok.int()
    exp_i = ex.to(torch.int32)
    # correctness on a few experts vs fp64 and vs Marlin (bf16 dequant) for the same rows
    part = w4_gemv(x, qw, sc, exp_i, rows, 4, bmr)
    got = part.sum(0)  # [U, BMR, N]
    err_p, err_m, ref_scale = 0.0, 0.0, 0.0
    for u in range(min(4, ex.numel())):
        e = int(ex[u])
        nib = torch.stack([(qw[e] >> (4 * b)) & 15 for b in range(8)], dim=-1)
        wq = torch.empty(K, N13, dtype=torch.float64, device=dev)
        wq[kk.expand_as(nib).reshape(-1), nn.expand_as(nib).reshape(-1)] = (nib.reshape(-1) - 8).double()
        wd = wq * sc[e][:, spos].double().repeat_interleave(32, 0)  # stored scales are column-permuted
        r = rows[u][rows[u] >= 0].long()
        ref = x[r].double() @ wd
        err_p = max(err_p, float((got[u, : r.numel()].double() - ref).abs().max()))
        ref_scale = max(ref_scale, float(ref.abs().max()))
    # Marlin gate_up GEMM for the same routing (block 8 alignment, as fused_marlin_moe at these M)
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    tw = torch.full(ids.shape, 1.0 / 8, dtype=torch.float32, device=dev)
    sid, eid, ntp = moe_align_block_size(ids, 8, E, None, ignore_invalid_experts=True)
    c1 = torch.empty(M * 8, N13, dtype=torch.bfloat16, device=dev)

    def marlin_gate_up():
        ops.moe_wna16_marlin_gemm(x, c1, qw, None, sc, None, None, ws, sid, eid, ntp, tw, moe_block_size=8,
                                  top_k=8, mul_topk_weights=False, b_q_type=scalar_types.uint4b8, size_m=M,
                                  size_n=N13, size_k=K, use_atomic_add=False, use_fp32_reduce=True,
                                  is_zp_float=False)
    marlin_gate_up()
    for u in range(min(4, ex.numel())):
        e = int(ex[u])
        nib = torch.stack([(qw[e] >> (4 * b)) & 15 for b in range(8)], dim=-1)
        wq = torch.empty(K, N13, dtype=torch.float64, device=dev)
        wq[kk.expand_as(nib).reshape(-1), nn.expand_as(nib).reshape(-1)] = (nib.reshape(-1) - 8).double()
        wd = wq * sc[e][:, spos].double().repeat_interleave(32, 0)  # stored scales are column-permuted
        for m in range(M):
            hit = (ids[m] == e).nonzero().flatten()
            if hit.numel():
                ref = x[m].double() @ wd
                err_m = max(err_m, float((c1[m * 8 + int(hit[0])].double() - ref).abs().max()))
    err_tm = 0.0
    for u in range(ex.numel()):
        e = int(ex[u])
        for slot, m in enumerate(rows[u].tolist()):
            if m >= 0:
                hit = int((ids[m] == e).nonzero()[0])
                err_tm = max(err_tm, float((got[u, slot] - c1[m * 8 + hit].float()).abs().max()))
    # Marlin down GEMM (w2 [E, NI/16, 2K] int4, top_k 1 on the M*8 activated rows), same routing
    qw2 = torch.randint(-2**31, 2**31 - 1, (E, NI // 16, 2 * K), dtype=torch.int32, device=dev)
    sc2 = (torch.rand(E, NI // 32, K, device=dev) * 0.02 + 0.005).to(torch.bfloat16)
    a2 = (torch.randn(M * 8, NI, device=dev) * 0.5).to(torch.bfloat16)
    c2 = torch.empty(M * 8, K, dtype=torch.bfloat16, device=dev)

    def marlin_down():
        ops.moe_wna16_marlin_gemm(a2, c2, qw2, None, sc2, None, None, ws, sid, eid, ntp, tw, moe_block_size=8,
                                  top_k=1, mul_topk_weights=True, b_q_type=scalar_types.uint4b8, size_m=M * 8,
                                  size_n=K, size_k=NI, use_atomic_add=False, use_fp32_reduce=True,
                                  is_zp_float=False)
    marlin_down()
    nbytes2 = ex.numel() * (NI // 16 * 2 * K * 4 + NI // 32 * K * 2)
    nbytes = ex.numel() * (K // 16 * 2 * N13 * 4 + K // 32 * N13 * 2)
    res = {"M": M, "distinct_experts": ex.numel(), "max_abs_ref": round(ref_scale, 3),
           "err_vs_fp64_triton_fp32": err_p, "err_vs_fp64_marlin": err_m,
           "max_abs_triton_minus_marlin": err_tm}
    t_m = graph_us(marlin_gate_up)
    res["marlin_gate_up_us"] = round(t_m, 2)
    res["marlin_GBps"] = round(nbytes / t_m / 1e3, 1)
    t_d = graph_us(marlin_down)
    res["marlin_down_us"] = round(t_d, 2)
    res["marlin_down_GBps"] = round(nbytes2 / t_d / 1e3, 1)
    for split in (2, 4, 8):
        t = graph_us(lambda: w4_gemv(x, qw, sc, exp_i, rows, split, bmr))
        res[f"triton_split{split}_us"] = round(t, 2)
        res[f"triton_split{split}_GBps"] = round(nbytes / t / 1e3, 1)
    out(test="gate_up GEMV on Marlin layout (prototype, no act, partials not reduced)", **res)
