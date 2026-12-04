#!/usr/bin/env python3
"""Op-level run-to-run determinism probe for the Qwen4 W4A16 forward on sm_86.

Each test builds realistic inputs once (TP=1 per-rank shapes from
meta/bf16/config.json), warms the op up, then calls it `--iters` times on the
*same* inputs and compares every output bitwise against call #0.

  python3 test_ops.py [--groups moe,gdn,qsa,dense,ctc,ple,sampler]
                      [--iters 20] [--perturb] [--jsonl out.jsonl]

`--perturb` overlaps a busy side stream with every call to provoke races /
scheduling-sensitive reductions (closer to a loaded server).
"""

import argparse
import json
import os
import sys
import time

import torch

TESTS = []
EXTRA_RECS = []
PERTURB = False
NOISE = None
DUMP_DIR = None
PROFILE = False


def test(name, group):
    def deco(fn):
        TESTS.append((group, name, fn))
        return fn

    return deco


def _cmp(ref, o):
    """(equal, max|diff| ignoring NaN, #elements that differ, #NaN mismatches)."""
    eq = torch.equal(ref, o)
    nd = int((ref != o).sum())
    if ref.dtype.is_floating_point:
        nref = torch.isnan(ref)
        no = torch.isnan(o)
        nmis = int((nref != no).sum())
        d = (ref.float() - o.float()).abs()
        d = d[~torch.isnan(d)]
        md = d.max().item() if d.numel() else 0.0
    else:
        nmis = 0
        md = 0.0 if eq else 1.0
    return eq, md, nd, nmis


def _noise():
    if not PERTURB or NOISE is None:
        return
    a, b, s = NOISE
    with torch.cuda.stream(s):
        for _ in range(6):
            torch.mm(a, b)


def _kernels(fn):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
    torch.cuda.synchronize()
    names = []
    for ev in prof.key_averages():
        if getattr(ev, "self_device_time_total", 0) > 0:
            names.append((ev.key, round(ev.self_device_time_total, 1)))
    names.sort(key=lambda kv: -kv[1])
    return [k for k, _ in names[:8]]


def run_case(group, name, fn, iters):
    t0 = time.time()
    _noise()
    if PROFILE:
        try:
            kernels = _kernels(fn)
        except Exception as e:  # profiling must never fail a case
            kernels = [f"<profile failed: {e}>"]
        print(json.dumps({"op": name, "kernels": kernels}), flush=True)
    out = fn()  # warmup (autotune, workspace allocation)
    torch.cuda.synchronize()
    warm = time.time() - t0

    outs = []
    times = []
    for _ in range(iters):
        _noise()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        o = fn()
        ev1.record()
        if not isinstance(o, (tuple, list)):
            o = (o,)
        outs.append(tuple(x.detach().clone() for x in o))
        times.append((ev0, ev1))
    torch.cuda.synchronize()
    ms = sorted(a.elapsed_time(b) for a, b in times)
    med_ms = ms[len(ms) // 2]

    eq = True
    md = 0.0
    nd = 0
    nmis = 0
    for i in range(1, iters):
        for ref, o in zip(outs[0], outs[i]):
            e, d, n, nm = _cmp(ref, o)
            eq = eq and e
            md = max(md, d)
            nd += n
            nmis += nm
    rec = {
        "op": name,
        "group": group,
        "iters": iters,
        "equal": bool(eq),
        "maxdiff": float(md),
        "ndiff": int(nd),
        "nan_mismatch": int(nmis),
        "perturb": PERTURB,
        "med_ms": round(med_ms, 4),
        "warm_s": round(warm, 2),
    }
    if DUMP_DIR:
        os.makedirs(DUMP_DIR, exist_ok=True)
        torch.save(outs[0], os.path.join(DUMP_DIR, f"{group}__{name}.pt"))
    print(json.dumps(rec), flush=True)
    return rec


# ---------------------------------------------------------------- dense GEMMs
def _dense(dev):
    h = 2048
    cases = {
        # per-rank TP2 column-parallel qkv: (16+2*2)*256/2
        "linear_qkv_M1": (torch.randn(1, h, device=dev, dtype=torch.bfloat16),
                          torch.randn(2560, h, device=dev, dtype=torch.bfloat16)),
        "linear_o_M1": (torch.randn(1, h, device=dev, dtype=torch.bfloat16),
                        torch.randn(h, h, device=dev, dtype=torch.bfloat16)),
        "linear_qkv_M1024": (torch.randn(1024, h, device=dev, dtype=torch.bfloat16),
                             torch.randn(2560, h, device=dev, dtype=torch.bfloat16)),
        # hyper-connection down: [T,256] x [256,8192]
        "linear_hc_down_M1024": (torch.randn(1024, 256, device=dev, dtype=torch.bfloat16),
                                 torch.randn(8192, 256, device=dev, dtype=torch.bfloat16)),
        # shared expert gate_up per rank: 2*512
        "linear_shared_M8": (torch.randn(8, h, device=dev, dtype=torch.bfloat16),
                             torch.randn(1024, h, device=dev, dtype=torch.bfloat16)),
    }
    for name, (x, w) in cases.items():
        def fn(x=x, w=w):
            return torch.nn.functional.linear(x, w)
        test(name, "dense")(fn)


# ------------------------------------------------------------------ Marlin MoE
def _moe(dev):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types

    E, topk, K, N = 256, 8, 2048, 512  # Qwen4 routed expert shape, per rank
    g = 32  # quant group size
    q1 = torch.randint(0, 2**31 - 1, (E, K // 16, N * 2 * 16 // 8),
                       device=dev, dtype=torch.int32)
    q2 = torch.randint(0, 2**31 - 1, (E, N // 16, K * 16 // 8),
                       device=dev, dtype=torch.int32)
    s1 = torch.rand(E, K // g, N * 2, device=dev, dtype=torch.bfloat16) + 1e-3
    s2 = torch.rand(E, N // g, K, device=dev, dtype=torch.bfloat16) + 1e-3

    for M in (1, 3, 1024):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        logits = torch.randn(M, E, device=dev, dtype=torch.float32)
        ids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)
        wts = torch.rand(M, topk, device=dev, dtype=torch.float32)
        wts = wts / wts.sum(-1, keepdim=True)

        def fn(x=x, logits=logits, ids=ids, wts=wts):
            return fused_marlin_moe(
                hidden_states=x,
                w1=q1,
                w2=q2,
                bias1=None,
                bias2=None,
                w1_scale=s1,
                w2_scale=s2,
                topk_weights=wts,
                topk_ids=ids,
                quant_type_id=scalar_types.uint4b8.id,
                global_num_experts=E,
                activation=MoEActivation.SILU,
            )

        test(f"marlin_moe_M{M}", "moe")(fn)

    # moe_align_block_size: token order inside an expert's block
    for M in (1, 1024):
        ids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)
        block = 8 if M == 1 else 64

        def fn(ids=ids, block=block):
            return moe_align_block_size(
                ids, block, E, None, ignore_invalid_experts=True
            )

        test(f"moe_align_block_size_M{M}", "moe")(fn)

    # ... and whether only the order changes (multiset of sorted ids invariant)
    ids = torch.randint(0, E, (1024, topk), device=dev, dtype=torch.int32)

    def fn_align_sorted(ids=ids):
        s, e, n = moe_align_block_size(ids, 64, E, None, ignore_invalid_experts=True)
        cnt = int(n.item())
        return (torch.sort(s[:cnt]).values, e[: int(torch.ceil(
            torch.tensor(cnt / 64.0)))])
    test("moe_align_block_size_M1024_sorted", "moe")(fn_align_sorted)

    # moe_sum over topk
    for M, dtype in ((1, torch.bfloat16), (1024, torch.bfloat16)):
        inp = torch.randn(M, topk, K, device=dev, dtype=dtype)
        out = torch.empty(M, K, device=dev, dtype=dtype)
        ids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)

        def fn(inp=inp, out=out, ids=ids):
            ops.moe_sum(inp, out, None, None)
            return out

        test(f"moe_sum_M{M}", "moe")(fn)

    # router
    for M in (1, 1024):
        g_out = torch.randn(M, E, device=dev, dtype=torch.float32)
        w = torch.empty(M, topk, device=dev, dtype=torch.float32)
        i = torch.empty(M, topk, device=dev, dtype=torch.int32)
        ti = torch.empty(M, topk, device=dev, dtype=torch.int32)

        def fn(g_out=g_out, w=w, i=i, ti=ti):
            ops.topk_softmax(w, i, ti, g_out, renormalize=True)
            return (w, i, ti)

        test(f"topk_softmax_router_M{M}", "moe")(fn)


# ------------------------------------------------------------------------- GDN
def _gdn(dev):
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule,
    )
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )

    H, HV, KD, VD = 16, 32, 128, 128
    nstates = 8

    # --- decode: packed recurrent delta rule (T=1..3) ---
    for B in (1, 3):
        mixed = torch.randn(B, 2 * H * KD + HV * VD, device=dev, dtype=torch.bfloat16)
        a = torch.randn(B, HV, device=dev, dtype=torch.bfloat16)
        b = torch.randn(B, HV, device=dev, dtype=torch.bfloat16)
        A_log = torch.randn(HV, device=dev, dtype=torch.float32)
        dt_bias = torch.randn(HV, device=dev, dtype=torch.float32)
        state0 = torch.randn(nstates, HV, KD, VD, device=dev, dtype=torch.float32)
        state = state0.clone()
        idx = torch.arange(B, device=dev, dtype=torch.int32)
        out = torch.empty(B, 1, HV, VD, device=dev, dtype=torch.bfloat16)

        def fn(state=state, state0=state0, mixed=mixed, a=a, b=b, A_log=A_log,
               dt_bias=dt_bias, idx=idx, out=out, Bb=B):
            state.copy_(state0)
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                scale=KD**-0.5, initial_state=state, out=out,
                ssm_state_indices=idx, use_qk_l2norm_in_kernel=True,
            )
            return (out.view(Bb, HV * VD), state)

        test(f"gdn_decode_packed_B{B}", "gdn")(fn)

    # --- prefill: FLA chunked delta rule (T=1024, one sequence) ---
    T = 1024
    q = torch.nn.functional.normalize(
        torch.randn(1, T, H, KD, device=dev, dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(1, T, H, KD, device=dev, dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    v = torch.randn(1, T, HV, VD, device=dev, dtype=torch.bfloat16) * 0.5
    gg = torch.nn.functional.logsigmoid(
        torch.randn(1, T, HV, device=dev, dtype=torch.float32) * 2
    ).contiguous()
    beta = torch.rand(1, T, HV, device=dev, dtype=torch.bfloat16).sigmoid()
    st0 = torch.randn(1, HV, VD, KD, device=dev, dtype=torch.float32)
    cu_cpu = torch.tensor([0, T], dtype=torch.int32)
    ci = prepare_chunk_indices(cu_cpu, 64).to(dev)
    co = prepare_chunk_offsets(cu_cpu, 64).to(dev)
    cu = cu_cpu.to(dev)

    def fn():
        st = st0.clone()
        o, _ = chunk_gated_delta_rule(
            q=q, k=k, v=v, g=gg, beta=beta, scale=KD**-0.5,
            initial_state=st, output_final_state=True, cu_seqlens=cu,
            chunk_indices=ci, chunk_offsets=co, use_qk_l2norm_in_kernel=False,
        )
        return (o, st)

    test("gdn_prefill_chunk_T1024", "gdn")(fn)

    # --- short conv (decode update + prefill fn) ---
    dim = 2 * H * KD + HV * VD
    w = torch.randn(dim, 4, device=dev, dtype=torch.bfloat16)
    bias = torch.randn(dim, device=dev, dtype=torch.bfloat16)
    cstate0 = torch.randn(nstates, dim, 3, device=dev, dtype=torch.bfloat16)
    for B in (1, 3):
        x0 = torch.randn(B, dim, device=dev, dtype=torch.bfloat16)
        cstate = cstate0.clone()
        idx = torch.arange(B, device=dev, dtype=torch.int32)

        def fn(cstate=cstate, cstate0=cstate0, x0=x0, idx=idx):
            cstate.copy_(cstate0)
            x = x0.clone()
            y = causal_conv1d_update(
                x, cstate, w, bias, "silu", conv_state_indices=idx,
                validate_data=False,
            )
            return (y, cstate)

        test(f"causal_conv1d_update_B{B}", "gdn")(fn)


# ------------------------------------------------------------------------- QSA
def _qsa(dev):
    from vllm.models.qwen4_exp.nvidia.ops import qsa as Q
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as QI

    npages, page, maxlen_pages = 512, 16, 2048  # 32k context worth of pages
    hdim, ihdim, ih = 256, 128, 4
    nkv, nq = 2, 16
    kc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
    page_table = torch.arange(maxlen_pages, device=dev, dtype=torch.int32).view(1, -1)

    # --- indexer: compressed-K score + persistent_topk ---
    ikc = torch.randn(npages, page, 1, ihdim, device=dev, dtype=torch.bfloat16)
    for rows, tag, dql in ((2, "decode_T2", 2), (1024, "prefill_T1024", 1)):
        q = torch.randn(rows, ih, ihdim, device=dev, dtype=torch.bfloat16)
        visible = torch.full((rows,), 64, device=dev, dtype=torch.int32)
        bi = torch.empty(rows, 2048 // 4, device=dev, dtype=torch.int32)
        if tag.startswith("decode"):
            def fn(q=q, ikc=ikc, page_table=page_table, visible=visible, bi=bi,
                   dql=dql):
                QI.qsa_select_paged_decode(
                    q, ikc, page_table, visible, token_topk=2048,
                    compress_ratio=4, decode_query_len=dql, block_indices=bi,
                    topk_backend="auto",
                )
                return bi
        else:
            qsl = torch.tensor([0, rows], device=dev, dtype=torch.int32)
            def fn(q=q, ikc=ikc, page_table=page_table, visible=visible, bi=bi,
                   qsl=qsl):
                QI.qsa_select_paged_prefill(
                    q, ikc, page_table, qsl, visible, token_topk=2048,
                    compress_ratio=4, max_query_len=rows, block_indices=bi,
                    max_seq_len=32768, topk_backend="auto",
                )
                return bi
        test(f"qsa_indexer_select_{tag}", "qsa")(fn)

    # raw persistent_topk (fp32 logits, k=512 over 32768 columns)
    from vllm import _custom_ops as ops
    for rows in (2,):
        logits = torch.randn(rows, 32768, device=dev, dtype=torch.float32)
        # force ties so the tie-break path is exercised deterministically
        logits[:, : 8] = 3.0
        vis = torch.full((rows,), 2048, device=dev, dtype=torch.int32)
        bi = torch.empty(rows, 512, device=dev, dtype=torch.int32)
        ws = torch.empty(1024 * 1024, dtype=torch.uint8, device=dev)

        def fn(logits=logits, vis=vis, bi=bi, ws=ws):
            torch.ops._C.persistent_topk(logits, vis, bi, ws, 512,
                                         logits.shape[1])
            return bi

        test("persistent_topk_f32_k512", "qsa")(fn)

        # Same calls, ids sorted: proves the *set* is exact and stable and only
        # the returned order varies (the attention kernel consumes it in order).
        def fn_sorted(logits=logits, vis=vis, bi=bi, ws=ws):
            torch.ops._C.persistent_topk(logits, vis, bi, ws, 512,
                                         logits.shape[1])
            return bi.sort(dim=-1, descending=True).values

        test("persistent_topk_f32_k512_sorted", "qsa")(fn_sorted)

    # --- sparse attention: prefill (single pass) and decode (split-K + merge) ---
    gate = torch.randn(1024, nq, hdim, device=dev, dtype=torch.bfloat16)
    bi = torch.randint(0, 64, (1024, 512), device=dev, dtype=torch.int32)
    pos = torch.arange(1024, device=dev, dtype=torch.int64)
    t2r = torch.zeros(1024, device=dev, dtype=torch.int32)
    q = torch.randn(1024, nq, hdim, device=dev, dtype=torch.bfloat16)

    def fn(q=q, kc=kc, vc=vc, bi=bi, page_table=page_table, t2r=t2r,
           gate=gate, pos=pos):
        return Q.qsa_sparse_paged_attention(
            q, kc, vc, bi, page_table, t2r, True, output_gate=gate,
            positions=pos, compress_ratio=4,
        )

    test("qsa_sparse_attn_prefill_T1024", "qsa")(fn)

    n = 2
    gate2 = torch.randn(n, nq, hdim, device=dev, dtype=torch.bfloat16)
    bi2 = torch.randint(0, 64, (n, 512), device=dev, dtype=torch.int32)
    pos2 = torch.tensor([512, 513], device=dev, dtype=torch.int64)
    t2r2 = torch.zeros(n, device=dev, dtype=torch.int32)
    q2 = torch.randn(n, nq, hdim, device=dev, dtype=torch.bfloat16)

    def fn(q2=q2, kc=kc, vc=vc, bi2=bi2, page_table=page_table, t2r2=t2r2,
           gate2=gate2, pos2=pos2):
        return Q.qsa_sparse_paged_attention(
            q2, kc, vc, bi2, page_table, t2r2, False, output_gate=gate2,
            positions=pos2, compress_ratio=4,
        )

    test("qsa_sparse_attn_decode_T2_splitk", "qsa")(fn)

    # --- hyper-connection mix kernels ---
    from vllm.models.qwen4_exp.nvidia.ops import hc
    for T in (2, 1024):
        x = torch.randn(T, 8192, device=dev, dtype=torch.bfloat16)
        gate = torch.randn(T, 8192, device=dev, dtype=torch.bfloat16)
        test(f"hc_gate_mix_T{T}", "qsa")(lambda x=x, gate=gate: hc.hc_gate_mix(x, gate, 4))
        xs = torch.randn(T, 1024, device=dev, dtype=torch.bfloat16)
        test(f"hc_silu_T{T}", "qsa")(lambda xs=xs: hc.hc_silu(xs, 4))


# ------------------------------------------------------------------------- PLE
def _ple(dev):
    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        _lookup_ple_embedding_from_pinned_kernel,
    )

    T = 1024
    input_ids = torch.randint(0, 248320, (T,), device=dev, dtype=torch.int64)
    qsl = torch.tensor([0, T], device=dev, dtype=torch.int32)
    ngram_context = torch.randint(0, 248320, (T, 2), device=dev, dtype=torch.int64)
    layer_mult = torch.tensor([1], device=dev, dtype=torch.int64)
    vocab_sizes = torch.full((16,), 10000000, device=dev, dtype=torch.int64)
    offsets = torch.zeros((16,), device=dev, dtype=torch.int64)

    def fn():
        return ple_ngram_ids(
            input_ids, qsl, ngram_context, layer_mult, vocab_sizes, offsets,
            eos_token_id=248044, heads_per_ngram=8,
        )

    test("ple_ngram_ids_T1024", "ple")(fn)

    # UVA byte-copy gather from pinned host memory
    rows = T * 16
    dim = 128
    host = torch.randint(0, 256, (200000, dim), dtype=torch.uint8).pin_memory()
    ids = torch.randint(0, 200000, (rows,), device=dev, dtype=torch.int64)
    out = torch.empty(rows, dim, device=dev, dtype=torch.uint8)
    BLOCK_D = 128

    def fn():
        _lookup_ple_embedding_from_pinned_kernel[(rows,)](
            host, ids, out, dim, 0, 200000, BLOCK_D=BLOCK_D,
        )
        return out

    test("ple_uva_lookup_T1024x16", "ple")(fn)


# ---------------------------------------------------------------------- sampler
def _sampler(dev):
    V = 124160
    logits = torch.randn(3, V, device=dev, dtype=torch.float32)
    logits_b = logits.to(torch.bfloat16)
    test("argmax_f32_decodeshape", "sampler")(
        lambda: torch.argmax(logits, dim=-1))
    test("argmax_bf16_decodeshape", "sampler")(
        lambda: torch.argmax(logits_b, dim=-1))
    # ties at the top: tie-break must be stable (lowest index)
    tied = torch.zeros(3, V, device=dev, dtype=torch.float32)
    tied[:, 7] = 1.0
    tied[:, 9] = 1.0
    test("argmax_tie_break", "sampler")(lambda: torch.argmax(tied, dim=-1))



# ---------------------------------------------- cross-shape (batch-invariance)
def _shape(dev):
    """Is row 0's value independent of the batch/shape? (batch-invariance)

    Everything below is bitwise-repeatable at a *fixed* shape; these checks show
    what changes when the same request is scheduled with a different number of
    rows (decode batch 1 vs 2, prefill chunk size), i.e. what has to be pinned
    for bitwise-identical repeats.
    """
    from vllm.models.qwen4_exp.nvidia.ops import qsa as Q

    def rep(name, ref, other, note=""):
        eq = torch.equal(ref, other)
        md = (ref.float() - other.float()).abs().max().item()
        rec = {"op": name, "group": "shape", "equal": bool(eq),
               "maxdiff": float(md), "note": note}
        EXTRA_RECS.append(rec)
        print(json.dumps(rec), flush=True)

    # dense GEMM: row 0 at M=1 vs M=3
    x1 = torch.randn(1, 2048, device=dev, dtype=torch.bfloat16)
    x3 = torch.randn(3, 2048, device=dev, dtype=torch.bfloat16)
    x3[0] = x1[0]
    w = torch.randn(2560, 2048, device=dev, dtype=torch.bfloat16)
    rep("dense_linear_M1_vs_M3", torch.nn.functional.linear(x1, w)[0],
        torch.nn.functional.linear(x3, w)[0])

    # Marlin MoE: row 0 at M=1 vs M=3
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe,
    )
    from vllm.scalar_type import scalar_types
    E, topk, K, N = 256, 8, 2048, 512
    q1 = torch.randint(0, 2**31 - 1, (E, K // 16, N * 2 * 16 // 8),
                       device=dev, dtype=torch.int32)
    q2 = torch.randint(0, 2**31 - 1, (E, N // 16, K * 16 // 8),
                       device=dev, dtype=torch.int32)
    s1 = torch.rand(E, K // 32, N * 2, device=dev, dtype=torch.bfloat16) + 1e-3
    s2 = torch.rand(E, N // 32, K, device=dev, dtype=torch.bfloat16) + 1e-3
    ids = torch.randint(0, E, (3, topk), device=dev, dtype=torch.int32)
    wts = torch.rand(3, topk, device=dev, dtype=torch.float32)
    for M in (1, 3):
        xx = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        out = fused_marlin_moe(
            hidden_states=xx, w1=q1, w2=q2, bias1=None, bias2=None,
            w1_scale=s1, w2_scale=s2, topk_weights=wts[:M], topk_ids=ids[:M],
            quant_type_id=scalar_types.uint4b8.id, global_num_experts=E,
            activation=MoEActivation.SILU,
        )
        if M == 1:
            moe1 = out[0].clone()
        else:
            moe3 = out[0].clone()
    rep("marlin_moe_M1_vs_M3", moe1, moe3)

    # QSA decode attention (split-K): row 0 at rows=1 vs rows=2
    npages, page, maxlen_pages = 512, 16, 2048
    hdim, nkv, nq = 256, 2, 16
    kc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
    page_table = torch.arange(maxlen_pages, device=dev, dtype=torch.int32).view(1, -1)
    R = 20
    q2t = torch.randn(R, nq, hdim, device=dev, dtype=torch.bfloat16)
    bi = torch.randint(0, 64, (R, 512), device=dev, dtype=torch.int32)
    pos = torch.arange(512, 512 + R, device=dev, dtype=torch.int64)
    t2r = torch.zeros(R, device=dev, dtype=torch.int32)
    gate = torch.randn(R, nq, hdim, device=dev, dtype=torch.bfloat16)
    o2 = Q.qsa_sparse_paged_attention(q2t, kc, vc, bi, page_table, t2r, False,
                                      output_gate=gate, positions=pos,
                                      compress_ratio=4)
    o1 = Q.qsa_sparse_paged_attention(q2t[:1], kc, vc, bi[:1], page_table, t2r[:1],
                                      False, output_gate=gate[:1], positions=pos[:1],
                                      compress_ratio=4)
    rep("qsa_attn_decode_rows1_vs_rows20", o1[0], o2[0],
        "num_splits/num_warps are keyed on rows*num_kv_heads")

    # GDN chunked prefill: first 512 tokens at T=512 vs T=1024
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule,
    )
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices, prepare_chunk_offsets,
    )
    H, HV, KD, VD = 16, 32, 128, 128
    q = torch.nn.functional.normalize(
        torch.randn(1, 1024, H, KD, device=dev, dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(1, 1024, H, KD, device=dev, dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    v = torch.randn(1, 1024, HV, VD, device=dev, dtype=torch.bfloat16) * 0.5
    g = torch.nn.functional.logsigmoid(
        torch.randn(1, 1024, HV, device=dev, dtype=torch.float32) * 2
    ).contiguous()
    beta = torch.rand(1, 1024, HV, device=dev, dtype=torch.bfloat16).sigmoid()
    cu = torch.tensor([0, 1024], device=dev, dtype=torch.int32)
    ci = prepare_chunk_indices(torch.tensor([0, 1024], dtype=torch.int32), 64).to(dev)
    co = prepare_chunk_offsets(torch.tensor([0, 1024], dtype=torch.int32), 64).to(dev)
    o_long, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta,
                                       scale=KD**-0.5, output_final_state=False,
                                       cu_seqlens=cu, chunk_indices=ci,
                                       chunk_offsets=co)
    cu2 = torch.tensor([0, 512], device=dev, dtype=torch.int32)
    o_short, _ = chunk_gated_delta_rule(q=q[:, :512], k=k[:, :512], v=v[:, :512],
                                        g=g[:, :512], beta=beta[:, :512],
                                        scale=KD**-0.5, output_final_state=False,
                                        cu_seqlens=cu2,
                                        chunk_indices=ci[:8], chunk_offsets=co[:8])
    rep("gdn_prefill_T512_vs_T1024", o_short[0], o_long[0][:512],
        "chunk size is fixed at 64, so prefill is chunk-invariant")

# ------------------------------------------------------------------------ main
GROUPS = {
    "dense": _dense,
    "moe": _moe,
    "gdn": _gdn,
    "qsa": _qsa,
    "ple": _ple,
    "sampler": _sampler,
    "shape": _shape,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="dense,moe,gdn,qsa,ple,sampler,shape")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--dump", default=None,
                    help="directory to save each test's first-iteration output")
    ap.add_argument("--profile", action="store_true",
                    help="print the CUDA kernels each op launches")
    a = ap.parse_args()

    global PERTURB, NOISE, DUMP_DIR, PROFILE
    PERTURB = a.perturb
    DUMP_DIR = a.dump
    PROFILE = a.profile

    torch.cuda.init()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    free, total = torch.cuda.mem_get_info()
    print(json.dumps({"cuda": torch.cuda.get_device_name(0),
                      "cap": torch.cuda.get_device_capability(0),
                      "free_MB": round(free / 2**20), "total_MB": round(total / 2**20),
                      "perturb": PERTURB, "iters": a.iters}), flush=True)

    if PERTURB:
        s = torch.cuda.Stream(device=dev)
        a1 = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
        b1 = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
        NOISE = (a1, b1, s)

    for g in a.groups.split(","):
        g = g.strip()
        if g and g in GROUPS:
            GROUPS[g](dev)

    recs = []
    for group, name, fn in TESTS:
        try:
            recs.append(run_case(group, name, fn, a.iters))
        except Exception as e:  # keep going: report the failure as a row
            import traceback
            rec = {"op": name, "group": group,
                   "error": f"{type(e).__name__}: {e}",
                   "tb": traceback.format_exc().splitlines()[-6:]}
            print(json.dumps(rec), flush=True)
            recs.append(rec)
    recs.extend(EXTRA_RECS)
    if a.jsonl:
        with open(a.jsonl, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
