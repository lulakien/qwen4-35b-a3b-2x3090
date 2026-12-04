"""Shared helpers for test_hcfuse.py / tune_hcfuse.py (run inside the vLLM image with /skinny86 mounted):
the unfused w8dense chain exactly as the stock GatedResidual + skinny86/w8dense overlay runs it, an fp64
reference, and CUDA-graph timing with weight-copy rotation (defeats the 6 MB L2, as in the model)."""
import os
import sys

import torch

sys.path.insert(0, os.environ.get("QWEN4_SKINNY86_DIR", "/skinny86"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hcfuse as F  # noqa: E402
import skinny86 as S  # noqa: E402
import w8_gemm as W8  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm, hc_gate_mix, hc_silu  # noqa: E402

HC, H, R, NI = 4, 2048, 256, 4
EPS = 1e-6


def w8_linear(x, q, s):
    """= low_latency_gemm._qwen4_w8_gemm (the w8dense apply())."""
    m = x.shape[0]
    cfg = S.plan_for(q.shape[0], q.shape[1], m, S.PLANS_W8) if m <= 16 else None
    if cfg is not None:
        return S.skinny_gemm(x.contiguous(), q, cfg, scale=s)
    if m <= W8.MAX_M:
        return W8.w8_gemm(x.contiguous(), q, s)
    return torch.nn.functional.linear(x, W8.dequant(q, s))


def unfused_mix(xn, wd, sd, wu, su, n_inj):
    """GatedResidual._down_and_inject + _up_gate_mix on sm_86 with w8dense weights (4 kernels)."""
    d = w8_linear(xn, wd, sd)
    if n_inj:
        low, inj, _ = d.split([R, n_inj, d.shape[1] - R - n_inj], dim=-1)
    else:
        low, inj = d, None
    low = hc_silu(low, HC)
    gate = w8_linear(low, wu, su)
    return hc_gate_mix(xn, gate, HC), inj


def ref_mix(xn, wd, sd, wu, su, n_inj):
    """fp64 reference from the same int8 weights, no intermediate rounding."""
    x = xn.double()
    d = x @ (wd.double() * sd.double()[:, None]).t()
    low = d[:, :R] / HC
    low = low * torch.sigmoid(low)
    g = torch.sigmoid(low @ (wu.double() * su.double()[:, None]).t())
    out = (g.view(-1, HC, H) * x.view(-1, HC, H)).sum(1) / HC
    return out, (d[:, R:R + n_inj] if n_inj else None)


def graph_time(fn, reps, rounds=7):
    """us per call, best of `rounds` replays of a graph holding `reps` calls fn(0..reps-1)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(0); fn(1)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    g.replay(); torch.cuda.synchronize()
    best = 1e9
    for _ in range(rounds):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3 / reps)
    del g
    return best


def random_weights(copies, n_w=272, seed=0):
    """int8 weights shaped like a combine-capable HC module, `copies` independent sets (+ norm weight)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for _ in range(copies):
        wd = torch.randn(n_w, HC * H, device="cuda", generator=gen, dtype=torch.float32) * 0.01
        wd[R + NI:] = 0
        wu = torch.randn(HC * H, R, device="cuda", generator=gen, dtype=torch.float32) * 0.05
        nw = torch.randn(HC * H, device="cuda", generator=gen) * 0.1
        out.append((*W8.quantize(wd.bfloat16()), *W8.quantize(wu.bfloat16()), nw.bfloat16()))
    return out


__all__ = ["F", "S", "W8", "grouped_gemma_rmsnorm", "unfused_mix", "ref_mix", "graph_time", "random_weights",
           "w8_linear", "HC", "H", "R", "NI", "EPS"]
