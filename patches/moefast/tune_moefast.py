"""Graph-timed sweep of warps per row bucket for the fused kernel and the routing kernel (how FUSED_WARPS /
TAIL_WARPS / MAX_M in moefast.py were chosen). usage: like test_moefast.py, script /k/tune_moefast.py [M,M,...]"""
import json, sys, torch
sys.path.insert(0, "/k"); sys.path.insert(0, "/skinny86"); sys.path.insert(0, "/detalign")
import moefast as MF, skinny86 as S86, vllm._custom_ops  # noqa
import moe_align_block_size as DA
from safetensors import safe_open
dev = "cuda"; TOPK = 8; L = 40
idx = json.load(open("/m/model.safetensors.index.json"))["weight_map"]
WS = []
for i in range(L):
    n = f"model.language_model.layers.{i}.mlp.gate.weight"
    with safe_open("/m/" + idx[n], "pt", device="cuda") as f:
        WS.append(f.get_tensor(n).contiguous())
E, K = WS[0].shape
def gt(fn, reps=50):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay(); torch.cuda.synchronize(); ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps): g.replay()
        b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) / reps * 1000 / L)
    return round(min(ts), 2)
def stock_topk(lg):
    M = lg.shape[0]
    w = torch.empty(M, TOPK, device=dev); i = torch.empty(M, TOPK, device=dev, dtype=torch.int32)
    torch.ops._moe_C.topk_softmax(w, i, torch.empty_like(i), lg, True, None, None); return w, i
Ms = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(1, 17))
for M in Ms:
    xs = [(torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16) for _ in range(L)]
    tbm = max(2, 1 << (M - 1).bit_length())
    bs = MF.marlin_block_size(M, TOPK, E)
    res = {"M": M}
    res["stock_router+detalign"] = gt(lambda: [DA.moe_align_block_size(stock_topk(S86.linear(x, w))[1], bs, E, None, ignore_invalid_experts=True) for x, w in zip(xs, WS)])
    tiles = S86.plan_for(E, K, M)
    ref = [stock_topk(S86.linear(x, w)) for x, w in zip(xs, WS)]
    if tiles is not None:
        for nw in (2, 4, 8, 16):
            MF.FUSED_WARPS[tbm] = nw
            ok = all(torch.equal(MF.route(x, w, None, TOPK, True, None, tiles=tuple(tiles))[1], r[1]) and
                     torch.equal(MF.route(x, w, None, TOPK, True, None, tiles=tuple(tiles))[0], r[0]) for x, w, r in zip(xs[:8], WS[:8], ref[:8]))
            res[f"fused_nw{nw}"] = (gt(lambda: [MF.route(x, w, None, TOPK, True, None, tiles=tuple(tiles)) for x, w in zip(xs, WS)]), ok)
    lgs = [S86.linear(x, w) for x, w in zip(xs, WS)]
    for nw in (2, 4, 8, 16):
        MF.TAIL_WARPS[tbm] = nw
        res[f"gate+tail_nw{nw}"] = gt(lambda: [MF.route(None, None, S86.linear(x, w), TOPK, True, None) for x, w in zip(xs, WS)])
        res[f"tail_only_nw{nw}"] = gt(lambda: [MF.route(None, None, lg, TOPK, True, None) for lg in lgs])
    print(json.dumps(res), flush=True)
