"""GDN MTP decode: stock CUDA op vs the image's Triton port (V-tiled grid) on the Qwen4 TP2 per-rank shapes.
Checks outputs + written states (max abs diff, bitwise), determinism, and graph timing with rotated states.
usage (in the vLLM image, 1 GPU): python3 /k/test_gdn86.py"""
import json
import torch
import vllm._custom_ops as ops
from vllm.third_party.flash_linear_attention.ops import fused_gdn_decode_post_conv_mtp as T

dev = "cuda"
H, HV, K, V = 8, 16, 128, 128
SLOTS = 64
torch.manual_seed(0)


def make(nreq, tpr):
    n = nreq * tpr
    mixed = (torch.randn(n, 2 * H * K + HV * V, device=dev) * 0.5).to(torch.bfloat16)
    a = torch.randn(n, HV, device=dev).to(torch.bfloat16)
    b = torch.randn(n, HV, device=dev).to(torch.bfloat16)
    A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.1
    idx = torch.arange(1, 1 + nreq * tpr, device=dev, dtype=torch.int32).view(nreq, tpr)
    cu = torch.arange(0, n + 1, tpr, device=dev, dtype=torch.int32)
    acc = torch.full((nreq,), tpr, device=dev, dtype=torch.int32)
    acc[0] = 1
    gate = torch.randn(n, HV, V, device=dev).to(torch.bfloat16)
    nw = (torch.rand(V, device=dev) + 0.5).to(torch.bfloat16)
    return mixed, a, b, A_log, dt_bias, idx, cu, acc, gate, nw


def run(fn, args, state, BV=None):
    mixed, a, b, A_log, dt_bias, idx, cu, acc, gate, nw = args
    out = torch.empty_like(gate)
    if fn == "cuda":
        ops.fused_gdn_decode_post_conv_mtp(mixed, a, b, A_log, dt_bias, idx, cu, acc, state, gate, nw, out,
                                           128 ** -0.5, 1e-6, "silu")
    elif fn.startswith("bv"):
        bv = int(fn[2:])
        HV_, V_ = out.shape[-2:]
        nreq = cu.numel() - 1
        sum_sq = torch.empty((out.shape[0], HV_, V_ // bv), dtype=torch.float32, device=out.device)
        T._gdn_mtp_update_kernel[(V_ // bv, nreq, HV_)](
            mixed, b, a, A_log, dt_bias, state, idx, cu, acc, out, sum_sq, mixed.stride(0), b.stride(0),
            a.stride(0), state.stride(0), idx.stride(0), idx.shape[1], 128 ** -0.5,
            H=H, HV=HV_, K=K, V=V_, BV=bv, num_warps=4 if bv >= 32 else 2)
        T._gdn_mtp_gated_rmsnorm_kernel[(nreq, HV_, idx.shape[1])](
            out, sum_sq, gate, nw, cu, gate.stride(0), 1e-6, HV=HV_, V=V_, NV=V_ // bv, SIGMOID_GATE=False,
            num_warps=2)
    else:
        T.fused_gdn_decode_post_conv_mtp_triton(mixed, a, b, A_log, dt_bias, idx, cu, acc, state, gate, nw, out,
                                                128 ** -0.5, 1e-6, "silu")
    return out


def graph_us(fn, args, states, reps=200):
    outs = []
    g = torch.cuda.CUDAGraph()
    run(fn, args, states[0])
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for st in states:  # one call per rotated state buffer (defeats L2 like 30 layers would)
            outs.append(run(fn, args, st))
    for _ in range(5):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); s.record()
    for _ in range(reps):
        g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / reps / len(states) * 1000


rows = []
for nreq, tpr in [(1, 1), (1, 3), (1, 8), (4, 3), (2, 8)]:
    args = make(nreq, tpr)
    base = torch.randn(SLOTS, HV, V, K, device=dev, dtype=torch.float32) * 0.1
    s_c, s_t = base.clone(), base.clone()
    o_c = run("cuda", args, s_c)
    o_t = run("triton", args, s_t)
    o_t2 = run("triton", args, base.clone())
    rep = torch.equal(o_t, o_t2)
    r = {"nreq": nreq, "tok_per_req": tpr,
         "out_equal": torch.equal(o_c, o_t), "out_maxdiff": (o_c.float() - o_t.float()).abs().max().item(),
         "out_ref_scale": o_c.float().abs().max().item(),
         "state_equal": torch.equal(s_c, s_t), "state_maxdiff": (s_c - s_t).abs().max().item(),
         "triton_repeatable": rep}
    states = [torch.randn(SLOTS, HV, V, K, device=dev, dtype=torch.float32) * 0.1 for _ in range(6)]
    r["cuda_us"] = round(graph_us("cuda", args, states), 2)
    r["triton_us"] = round(graph_us("triton", args, states), 2)
    for bv in (8, 16, 64):
        r[f"bv{bv}_us"] = round(graph_us(f"bv{bv}", args, states), 2)
        o_b = run(f"bv{bv}", args, base.clone())
        r[f"bv{bv}_out_maxdiff"] = (o_c.float() - o_b.float()).abs().max().item()
    print(json.dumps(r), flush=True)
