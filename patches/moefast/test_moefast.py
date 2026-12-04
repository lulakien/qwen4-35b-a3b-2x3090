"""moefast vs the stock routing chain, on real router weights (one GPU, in the vLLM image).

usage (from the repo root; mounts the patched router/Marlin files over the image's, like the overlay does):
  source launch/image.env; V=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe
  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=1"' -e TRITON_CACHE_DIR=/tc \\
    -e QWEN4_MOEFAST=1 -e QWEN4_MOEFAST_DIR=/k -v ~/.cache/skinny86-triton:/tc -v $PWD/patches/moefast:/k \\
    -v $PWD/patches/moefast/moe_runner.py:$V/runner/moe_runner.py:ro \\
    -v $PWD/patches/moefast/marlin_moe.py:$V/experts/marlin_moe.py:ro \\
    -v $PWD/patches/detalign:/detalign:ro -v $PWD/patches/skinny86:/skinny86:ro \\
    -v /home/eren/ai/models/qwen4-35b-a3b-w4a16-fp8ple:/m:ro --entrypoint python3 $IMAGE /k/test_moefast.py

(a) topk_ids / topk_weights bitwise vs the stock chain on real router weights of 5 layers (incl. MTP),
    M in {1,2,3,4,6,8,9,12,16}, with and without CUDA-graph padding rows: gate GEMM (skinny86.linear =
    production with the skinny86 overlay; F.linear = cuBLAS) -> torch.ops._moe_C.topk_softmax. moefast runs fused
    (its own GEMM with skinny86's tiles; logits checked bitwise against skinny86) where skinny86 has a plan, else
    the routing kernel on the stock gate's logits; plus near-zero / all-zero logits (exact fallback path).
(b) alignment == the detalign contract (torch reference: experts ascending, segments padded to block_size,
    route order inside a segment, tail sorted = numel, tail expert_ids = -1, ntp = total), == the original
    detalign kernel, and == the stock CUDA op up to the order inside segments; M > 16 through align().
(c) 20x repeat and CUDA-graph replay bit-identical (4 layers per graph: counter reuse), concurrent streams.
(e) end to end through the patched modules: moefast.runner_route on a runner-shaped object (eligibility,
    skinny86 detection, stash) -> patched fused_marlin_moe (random int4 Marlin experts at the TP=2 shapes):
    output bitwise equal to stock topk + detalign layout, repeatable, graph-replayable; the patched
    moe_runner.py imports with the hook active.
(d) timing inside CUDA graphs, 40 distinct layers back to back (routing part per layer, µs), plus Marlin.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/k")
sys.path.insert(0, "/skinny86")
import moefast as MF  # noqa: E402
import skinny86 as S86  # noqa: E402
import vllm._custom_ops as ops  # noqa: E402
from safetensors import safe_open  # noqa: E402

sys.path.insert(0, "/detalign")
import moe_align_block_size as DA  # noqa: E402

dev = "cuda"
TOPK = 8
OK = [True]


def out(**kw):
    print(json.dumps(kw), flush=True)


def check(name, cond, **kw):
    if not cond:
        OK[0] = False
        out(FAIL=name, **kw)
    return cond


# ---------------------------------------------------------------- weights
idx = json.load(open("/m/model.safetensors.index.json"))["weight_map"]
names = [f"model.language_model.layers.{i}.mlp.gate.weight" for i in range(40)] + ["mtp.layers.0.mlp.gate.weight"]
WS = []
for n in names:
    with safe_open("/m/" + idx[n], "pt", device="cuda") as f:
        WS.append(f.get_tensor(n).contiguous())
E, K = WS[0].shape
TEST_LAYERS = [0, 13, 27, 39, 40]  # 40 = MTP layer
out(info="router weights", layers=len(WS), shape=[E, K], dtype=str(WS[0].dtype), moefast_enabled=MF.ENABLED)


# ---------------------------------------------------------------- reference chains
def gate_skinny(x, w):
    return S86.linear(x, w)  # the stock gate with the skinny86 overlay (tuned plan, or F.linear at M=1)


def gate_cublas(x, w):
    return F.linear(x, w)


def stock_topk(lg, pad=None):
    M = lg.shape[0]
    w = torch.empty(M, TOPK, dtype=torch.float32, device=dev)
    i = torch.empty(M, TOPK, dtype=torch.int32, device=dev)
    t = torch.empty(M, TOPK, dtype=torch.int32, device=dev)
    ops.topk_softmax(w, i, t, lg, True, None, pad)
    return w, i, t


def stock_align(ids, bs):
    ms, mb = MF.align_sizes(ids.numel(), E, bs)
    s = torch.empty(ms, dtype=torch.int32, device=dev)
    e = torch.empty(mb, dtype=torch.int32, device=dev)
    n = torch.empty(1, dtype=torch.int32, device=dev)
    ops.moe_align_block_size(ids, E, bs, s, e, n, None, None)
    return s, e, n


def detalign_orig(ids, bs):
    ms, mb = MF.align_sizes(ids.numel(), E, bs)
    s = torch.empty(ms, dtype=torch.int32, device=dev)
    e = torch.empty(mb, dtype=torch.int32, device=dev)
    n = torch.empty(1, dtype=torch.int32, device=dev)
    DA._det_moe_align(ids, E, bs, s, e, n)
    return s, e, n


def ref_layout(ids, bs):
    """The contract, in torch: experts ascending, segments padded to bs, route order inside, ids outside [0,E)
    skipped, tail sorted = numel, tail expert_ids = -1."""
    flat = ids.reshape(-1).long()
    numel = flat.numel()
    ms, mb = MF.align_sizes(numel, E, bs)
    valid = (flat >= 0) & (flat < E)
    cnt = torch.bincount(flat[valid], minlength=E)
    padded = (cnt + bs - 1) // bs * bs
    offs = torch.cumsum(padded, 0) - padded
    total = int(padded.sum())
    r = torch.arange(numel, device=dev)[valid]
    e = flat[valid]
    order = torch.argsort(e * numel + r)
    e, r = e[order], r[order]
    first = torch.searchsorted(e, e, side="left")
    pos = offs[e] + (torch.arange(e.numel(), device=dev) - first)
    s = torch.full((ms,), numel, dtype=torch.int32, device=dev)
    s[pos] = r.int()
    x = torch.full((mb,), -1, dtype=torch.int32, device=dev)
    x[pos // bs] = e.int()
    return s, x, torch.tensor([total], dtype=torch.int32, device=dev)


def same_layout_as_stock(a, st, bs):
    """vs the stock CUDA op: same ntp, expert_ids, tails and per-segment route sets."""
    s1, e1, n1 = a
    s0, e0, n0 = st
    t = int(n0.item())
    if int(n1.item()) != t or not torch.equal(e0, e1) or not torch.equal(s0[t:], s1[t:]):
        return False
    seg = e0[: t // bs].repeat_interleave(bs)
    key0 = (seg.long() << 32) + s0[:t].long()
    key1 = (seg.long() << 32) + s1[:t].long()
    return torch.equal(key0.sort().values, key1.sort().values)


def bits(t):
    return t.contiguous().view(torch.int32)


def make_x(M, kind, g):
    if kind == "randn":
        return torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    if kind == "clustered":  # few base tokens + small noise: experts repeat across tokens (multi-route segments)
        base = torch.randn(max(1, M // 4), K, device=dev, generator=g)
        x = base[torch.randint(0, base.shape[0], (M,), device=dev, generator=g)]
        return (x + 0.05 * torch.randn(M, K, device=dev, generator=g)).to(torch.bfloat16)
    if kind == "dup":  # exact duplicate tokens
        return torch.randn(1, K, device=dev, generator=g).to(torch.bfloat16).expand(M, K).contiguous()
    if kind == "scaled":
        return (3.0 * torch.randn(M, K, device=dev, generator=g)).to(torch.bfloat16)
    raise ValueError(kind)


g = torch.Generator(device=dev)
g.manual_seed(1234)

# ---------------------------------------------------------------- (a) + (b): exactness and layout, M <= 16
def moefast_route(x, w, pad, via_skinny):
    """What runner_route does: fused where the stock gate runs skinny86 tiles, else stock gate + routing kernel."""
    tiles = S86.plan_for(E, K, x.shape[0]) if via_skinny else None
    if tiles is not None:
        return MF.route(x, w, None, TOPK, True, pad, tiles=tuple(tiles)), True
    return MF.route(None, None, (gate_skinny if via_skinny else gate_cublas)(x, w), TOPK, True, pad), False


MS = (1, 2, 3, 4, 6, 8, 9, 12, 16)
KINDS = ("randn", "clustered", "dup", "scaled", "tiny", "zero")
for M in MS:
    st = {"rows": 0, "ids_eq": 0, "w_bits_eq": 0, "calls": 0, "fused_calls": 0, "layout_ref": 0,
          "layout_detalign": 0, "layout_stock": 0, "multi_route_segments": 0, "padded_rows": 0}
    for li in TEST_LAYERS:
        w = WS[li]
        for kind in KINDS:
            for trial in range(6 if kind not in ("tiny", "zero") else 2):
                if kind == "tiny":
                    x = (torch.randn(M, K, device=dev, generator=g) * 2e-5).to(torch.bfloat16)
                elif kind == "zero":
                    x = torch.zeros(M, K, device=dev, dtype=torch.bfloat16)
                else:
                    x = make_x(M, kind, g)
                pad = None
                if trial % 3 == 2 and M > 1:  # CUDA-graph padding rows at the end
                    pad = torch.zeros(M, dtype=torch.bool, device=dev)
                    pad[M - max(1, M // 3):] = True
                    st["padded_rows"] += int(pad.sum()) * 2
                bs = MF.marlin_block_size(M, TOPK, E)
                for via_skinny in (True, False):
                    lg = (gate_skinny if via_skinny else gate_cublas)(x, w)
                    w0, i0, _ = stock_topk(lg, pad)
                    (w1, i1, (s1, e1, n1, bs1)), fused = moefast_route(x, w, pad, via_skinny)
                    check("block_size", bs1 == bs, M=M)
                    st["calls"] += 1
                    st["fused_calls"] += fused
                    st["rows"] += M
                    st["ids_eq"] += int((i0 == i1).all(dim=1).sum())
                    st["w_bits_eq"] += int((bits(w0) == bits(w1)).all(dim=1).sum())
                    lay = (s1, e1, n1)
                    st["layout_ref"] += all(torch.equal(a, b) for a, b in zip(lay, ref_layout(i1, bs)))
                    st["layout_detalign"] += all(torch.equal(a, b) for a, b in zip(lay, detalign_orig(i1, bs)))
                    st["layout_stock"] += same_layout_as_stock(lay, stock_align(i1, bs), bs)
                    st["multi_route_segments"] += int((torch.bincount(i1[i1 >= 0], minlength=E) > 1).sum())
    good = (st["ids_eq"] == st["rows"] and st["w_bits_eq"] == st["rows"]
            and st["layout_ref"] == st["calls"] and st["layout_detalign"] == st["calls"]
            and st["layout_stock"] == st["calls"])
    check("exact", good, M=M)
    out(test="a+b exactness/layout (skinny86 and cuBLAS gate)", M=M, ok=good, **st)

# the fused kernel's own GEMM == skinny86 (bf16 bits), every planned M
same = []
for M in range(2, 17):
    tiles = tuple(S86.plan_for(E, K, M))
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    MF.route(x, WS[5], None, TOPK, True, None, tiles=tiles)
    torch.cuda.synchronize()
    lg_ws = MF._WS[(x.device, torch.cuda.current_stream().cuda_stream, E, tiles[2])][1][: M * E].view(M, E)
    same.append(torch.equal(lg_ws, S86.skinny_gemm(x, WS[5], tiles)))
check("fused_logits", all(same))
out(test="fused kernel logits == skinny86.skinny_gemm (bf16 bitwise), M = 2..16", ok=all(same),
    fused_warps=MF.FUSED_WARPS, skinny86_warps=S86.plan_for(E, K, 3)[3])

# ---------------------------------------------------------------- (b) M > 16 through align() (detalign kernel)
for M in (17, 24, 48, 128, 512, 2048, 8192):
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    pad = torch.zeros(M, dtype=torch.bool, device=dev)
    pad[M - M // 5:] = True
    res = {}
    for tag, p in (("nopad", None), ("pad", pad)):
        ids = stock_topk(gate_cublas(x, WS[3]), p)[1]
        bs = MF.marlin_block_size(M, TOPK, E)
        a = MF.align(ids, bs, E, None)
        rep = all(all(torch.equal(u, v) for u, v in zip(MF.align(ids, bs, E, None), a)) for _ in range(20))
        res[tag] = dict(bs=bs, contract=all(torch.equal(u, v) for u, v in zip(a, ref_layout(ids, bs))),
                        stock_sets=same_layout_as_stock(a, stock_align(ids, bs), bs), repeat20=rep)
        check("large_M", res[tag]["contract"] and res[tag]["stock_sets"] and rep, M=M, tag=tag)
    out(test="b large-M align() = detalign kernel", M=M, **res)

ids = stock_topk(gate_cublas(torch.randn(8, K, device=dev, dtype=torch.bfloat16, generator=g), WS[0]),
                 torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.bool, device=dev))[1]
d = detalign_orig(ids, 8)
out(info="original detalign kernel on padding ids (-1)", contract=all(torch.equal(u, v) for u, v in
                                                                     zip(d, ref_layout(ids, 8))),
    stock_sets=same_layout_as_stock(d, stock_align(ids, 8), 8))

# stash hand-off (what fused_topk -> fused_marlin_moe does)
lg = gate_skinny(torch.randn(3, K, device=dev, dtype=torch.bfloat16, generator=g), WS[0])
w1, i1, (s1, e1, n1, bs) = MF.route(None, None, lg, TOPK, True, None)
MF.stash(i1, E, (s1, e1, n1, bs))
a = MF.align(i1, bs, E, None)
b = MF.align(i1, bs, E, None)  # stash consumed -> detalign kernel: same content, new tensors
c = MF.align(i1, 16, E, None)  # other block size -> recomputed
check("stash", a[0] is s1 and b[0] is not s1 and all(torch.equal(u, v) for u, v in zip(a, b))
      and all(torch.equal(u, v) for u, v in zip(c, ref_layout(i1, 16))))
out(test="stash hand-off", ok=OK[0])

# ---------------------------------------------------------------- (c) repeat + CUDA graph replay
for M in (1, 3, 8, 16):
    xs = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    pad = torch.zeros(M, dtype=torch.bool, device=dev)

    def run(layers=(0, 13, 27, 40)):
        res = []
        for li in layers:
            (w_, i_, (s_, e_, n_, _)), _ = moefast_route(xs, WS[li], pad, True)
            res += [w_, i_, s_, e_, n_]
        return res

    ref = [t.clone() for t in run()]
    rep = all(all(torch.equal(a, b) for a, b in zip(run(), ref)) for _ in range(20))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        gout = run()
    graph_ok = True
    for it in range(30):
        xs.copy_(torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g))
        pad.copy_(torch.rand(M, device=dev, generator=g) < (0.3 if it % 2 else 0.0))
        eager = [t.clone() for t in run()]
        for _ in range(3):
            gph.replay()
            torch.cuda.synchronize()
            graph_ok &= all(torch.equal(a, b) for a, b in zip(gout, eager))
    check("repeat_graph", rep and graph_ok, M=M)
    out(test="c repeat20 + graph replay (4 layers/graph, 30 inputs x 3 replays, random padding)", M=M,
        fused=S86.plan_for(E, K, M) is not None, repeat20=rep, graph_replay_bit_identical=graph_ok)

xcs = [torch.randn(3 + i, K, device=dev, dtype=torch.bfloat16, generator=g) for i in range(3)]
refs = [moefast_route(x, WS[i], None, True)[0] for i, x in enumerate(xcs)]
streams = [torch.cuda.Stream() for _ in xcs]
torch.cuda.synchronize()
conc_ok = True
for _ in range(50):
    res = [None] * 3
    for i, (st_, x) in enumerate(zip(streams, xcs)):
        with torch.cuda.stream(st_):
            res[i] = moefast_route(x, WS[i], None, True)[0]
    torch.cuda.synchronize()
    for r, q in zip(res, refs):
        conc_ok &= all(torch.equal(u, v) for u, v in zip(r[:2], q[:2])) and all(
            torch.equal(u, v) for u, v in zip(r[2][:3], q[2][:3]))
check("streams", conc_ok)
out(test="c concurrent streams (per-stream scratch/counters)", ok=conc_ok)

# ---------------------------------------------------------------- (e) end to end through the patched modules
import types  # noqa: E402

from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as MM  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter  # noqa: E402
from vllm.model_executor.layers.fused_moe.runner import moe_runner as MR  # noqa: E402
from vllm.scalar_type import scalar_types  # noqa: E402

patched = MR._moefast is MF and MM._moefast is MF
out(info="patched vLLM modules loaded (same moefast module object)", moe_runner_hook=MR._moefast is MF,
    marlin_moe_hook=MM._moefast is MF)


class Qwen4ExpLowLatencyLinearMethod:  # name-matched stand-in for skinny86's quant method on the gate
    pass


sys.modules[MF._LL_GEMM_MOD] = types.SimpleNamespace(_SKINNY86=S86)


def fake_runner(w, skinny=True):
    """The attributes MoERunner exposes that runner_route / _static_ok read, for Qwen4's layers at TP=2."""
    gate = types.SimpleNamespace(weight=w, bias=None, out_dtype=None, is_unquantized=True,
                                 quant_method=Qwen4ExpLowLatencyLinearMethod() if skinny else object())
    gate_fn = gate_skinny if skinny else gate_cublas

    class Gate:
        def __getattr__(self, k):
            return getattr(gate, k)

        def __call__(self, x):
            return gate_fn(x, w), None

    r = types.SimpleNamespace(
        gate=Gate(), router=FusedTopKRouter(top_k=TOPK, global_num_experts=E, renormalize=True),
        _fse_fuse_gate=False, moe_config=types.SimpleNamespace(pcp_size=1, is_sequence_parallel=False),
        routed_input_transform=None, routed_scaling_factor=1.0, enable_dbo=False, do_naive_dispatch_combine=False,
        expert_map=None, routed_experts=types.SimpleNamespace(quant_method=types.SimpleNamespace(is_monolithic=False)),
        _quant_method=types.SimpleNamespace(topk_indices_dtype=None), layer_name="test.mlp.experts")
    return r


NI = 256  # moe_intermediate_size 512 / TP 2
gen = torch.Generator(device=dev)
gen.manual_seed(7)
w13 = torch.randint(-2**31, 2**31 - 1, (E, K // 16, 2 * NI * 2), dtype=torch.int32, device=dev, generator=gen)
w2 = torch.randint(-2**31, 2**31 - 1, (E, NI // 16, K * 2), dtype=torch.int32, device=dev, generator=gen)
s13 = (torch.rand(E, K // 32, 2 * NI, device=dev, generator=gen) * 0.02 + 0.005).to(torch.bfloat16)
s2 = (torch.rand(E, NI // 32, K, device=dev, generator=gen) * 0.02 + 0.005).to(torch.bfloat16)
QT = scalar_types.uint4b8.id


def marlin(x, w, ids):
    return MM.fused_marlin_moe(x, w13, w2, None, None, s13, s2, w, ids, quant_type_id=QT, global_num_experts=E,
                               activation=MoEActivation.SILU)


def marlin_with_layout(x, w, ids, layout, bs):
    s_, e_, n_ = layout
    o = MM._fused_marlin_moe(x, w13, w2, None, None, s13, s2, w, TOPK, scalar_types.uint4b8, False, None, bs,
                             s_, e_, n_, activation=MoEActivation.SILU, topk_ids=ids).view(-1, TOPK, K)
    return o.sum(dim=1)


def moe_layer(runner, x):
    """_forward_impl's routed part with the hook: runner_route, else the stock gate + router."""
    r = MF.runner_route(runner, x)
    if r is None:
        lg = runner.gate(x)[0]
        r = runner.router.select_experts(hidden_states=x, router_logits=lg)
    return marlin(x, *r), r


for skinny in (True, False):
    runner = fake_runner(WS[7], skinny)
    for M in (1, 3, 4, 8, 12, 16, 24, 64):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
        lg = (gate_skinny if skinny else gate_cublas)(x, WS[7])
        bs = MF.marlin_block_size(M, TOPK, E)
        o1, (w_, ids_) = moe_layer(runner, x)
        w0, i0, _ = stock_topk(lg)
        ref = marlin_with_layout(x, w0, i0, detalign_orig(i0, bs), bs)
        rep = all(torch.equal(moe_layer(runner, x)[0], o1) for _ in range(20))
        stock_outs = [marlin_with_layout(x, w0, i0, stock_align(i0, bs), bs) for _ in range(20)]
        stock_distinct = len({bytes(o.view(torch.int16).cpu().numpy()) for o in stock_outs})
        xs = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            moe_layer(runner, xs)
        torch.cuda.current_stream().wait_stream(s)
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            go = moe_layer(runner, xs)[0]
        gph.replay()
        torch.cuda.synchronize()
        graph_ok = torch.equal(go, o1)
        good = torch.equal(o1, ref) and torch.equal(w_, w0) and torch.equal(ids_, i0) and rep and graph_ok
        check("e2e", good and patched, M=M, skinny=skinny)
        out(test="e end-to-end runner_route -> patched fused_marlin_moe", gate="skinny86" if skinny else "cuBLAS",
            M=M, path=("fused" if skinny and runner._moefast_static["tiles"].get(M) else "gate+kernel")
            if M <= MF.MAX_M else "stock router + align() detalign kernel",
            out_eq_stock_topk_plus_detalign=torch.equal(o1, ref), repeat20=rep, graph_replay=graph_ok,
            stock_cuda_align_distinct_outputs_in_20_runs=stock_distinct)


# ---------------------------------------------------------------- (d) timing in CUDA graphs
def graph_time(fn, reps=50, L=40):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        fn()
    for _ in range(5):
        gph.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            gph.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / reps * 1000 / L)
    ts.sort()
    return round(ts[0], 2), round(ts[len(ts) // 2], 2)


L = 40
for M in (1, 3, 4, 8, 16):
    xs = [torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g) for _ in range(L)]
    bs = MF.marlin_block_size(M, TOPK, E)

    def chain(gate, align):
        def f():
            for li in range(L):
                ids = stock_topk(gate(xs[li], WS[li]))[1]
                align(ids, bs)
        return f

    plan = S86.plan_for(E, K, M)

    def moefast_fused():
        for li in range(L):
            MF.route(xs[li], WS[li], None, TOPK, True, None, tiles=tuple(plan))

    def moefast_gate(gate):
        def f():
            for li in range(L):
                MF.route(None, None, gate(xs[li], WS[li]), TOPK, True, None)
        return f

    lgs = [gate_skinny(x, w) for x, w in zip(xs, WS)]
    # what runner_route does with the shipped config (skinny86 overlay on)
    if M > MF.MAX_M:
        cfg_name, cfg_fn = "stock router (skinny86 gate) + detalign kernel", chain(gate_skinny, detalign_orig)
    elif plan is not None and MF.row_bucket(M) in MF.FUSED_WARPS:
        cfg_name, cfg_fn = "1 fused kernel", moefast_fused
    else:
        cfg_name, cfg_fn = "skinny86 gate + 1 kernel", moefast_gate(gate_skinny)
    rows = {
        "stock: skinny86 gate + topk_softmax + moe_align (CUDA, 2 kernels)": chain(gate_skinny, stock_align),
        "stock: cuBLAS gate + topk_softmax + moe_align": chain(gate_cublas, stock_align),
        "stock router (skinny86 gate) + detalign": chain(gate_skinny, detalign_orig),
        "stock router (cuBLAS gate) + detalign": chain(gate_cublas, detalign_orig),
        "MOEFAST AS SHIPPED, skinny86 on: " + cfg_name: cfg_fn,
        "moefast skinny86 gate + 1 kernel": moefast_gate(gate_skinny),
        "moefast without skinny86 (cuBLAS gate + 1 kernel)": moefast_gate(gate_cublas),
        **({"moefast 1 fused kernel (forced)": moefast_fused} if plan is not None else {}),
        "  gate GEMM alone (skinny86)": lambda: [gate_skinny(x, w) for x, w in zip(xs, WS)],
        "  topk_softmax + moe_align alone (stock)": lambda: [stock_align(stock_topk(lg)[1], bs) for lg in lgs],
        "  topk_softmax + detalign alone": lambda: [detalign_orig(stock_topk(lg)[1], bs) for lg in lgs],
        "  moefast routing kernel alone (on given logits)": lambda: [MF.route(None, None, lg, TOPK, True, None)
                                                                    for lg in lgs],
    }
    for name, fn in rows.items():
        mn, med = graph_time(fn)
        out(test="d timing (us per layer, graph of 40 layers)", M=M, chain=name, min=mn, median=med)

# Marlin MoE at decode shapes (for notes/moefast.md, Phase 2): per-layer time and effective weight bandwidth
for M in (1, 3, 8, 16):
    xs = [torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g) * 0.5 for _ in range(8)]
    routed = [stock_topk(gate_skinny(x, WS[i]))[:2] for i, x in enumerate(xs)]
    nexp = sum(int(torch.unique(r[1]).numel()) for r in routed) / len(routed)

    def f():
        for x, (w_, i_) in zip(xs, routed):
            marlin(x, w_, i_)
    mn, med = graph_time(f, reps=20, L=len(xs))
    per_expert = (w13[0].numel() + w2[0].numel()) * 4 + (s13[0].numel() + s2[0].numel()) * 2
    out(test="d Marlin MoE (routing + gate_up + act + down + sum), random int4 experts", M=M,
        distinct_experts=round(nexp, 1), us_per_layer=med,
        weight_GBps=round(nexp * per_expert / (med * 1e-6) / 1e9, 1))

print("ALL_OK" if OK[0] else "FAILED", flush=True)
