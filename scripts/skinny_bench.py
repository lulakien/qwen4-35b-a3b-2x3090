"""Micro-benchmark: cuBLAS F.linear vs vLLM's CuTe-DSL shape_dynamic_skinny_gemm on this GPU, for the
per-rank (N, K) shapes of Qwen4-35B-A3B at TP2 and token counts M. Searches SkinnyGemmConfig per (N,K,M),
checks max abs error vs fp32 reference, prints a plan table. Run inside the vLLM image."""
import argparse
import itertools
import json
import sys

import torch
import torch.nn.functional as F

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig, shape_dynamic_skinny_gemm)


def bench(fn, iters=200):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters // 20):
        g.replay()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) * 1e3 / iters  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="6144x2048,32x2048,2048x2048,5248x2048,512x2048,2048x256,272x8192,8192x256,256x2048,124160x2048,1024x2048,1024x4096")
    ap.add_argument("--ms", default="1,2,3,4,8,16")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    print("cutedsl available:", shape_dynamic_skinny_gemm.is_available(), torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(0)
    results = {}
    blocks = [32, 64, 128, 160, 256]
    outs = [1, 2, 4]
    unrolls = [1, 2, 4]
    vws = [2, 4, 8]
    for sh in a.shapes.split(","):
        n, k = map(int, sh.split("x"))
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        for m in map(int, a.ms.split(",")):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            ref = (x.float() @ w.float().t())
            t_cub = bench(lambda: F.linear(x, w))
            e_cub = (F.linear(x, w).float() - ref).abs().max().item()
            best = None
            cands = list(itertools.product(blocks, outs, unrolls, vws))
            if a.quick:
                cands = [(128, 2, 2, 4), (64, 2, 2, 8), (128, 1, 4, 4), (32, 1, 1, 4), (64, 4, 2, 2)]
            for bs, op, ku, vw in cands:
                if k % (vw) or (k // vw) % 1:
                    continue
                cfg = SkinnyGemmConfig(m, bs, op, k_unroll=ku, vector_width=vw)
                try:
                    y = shape_dynamic_skinny_gemm(x, w, cfg)
                    torch.cuda.synchronize()
                    err = (y.float() - ref).abs().max().item()
                    if err > 4 * max(e_cub, 1e-3) + 1e-2:
                        continue
                    t = bench(lambda: shape_dynamic_skinny_gemm(x, w, cfg))
                except Exception as exc:  # unsupported combination
                    if best is None and cands.index((bs, op, ku, vw)) == 0:
                        print("  first config failed:", repr(exc)[:300], flush=True)
                    continue
                if best is None or t < best[0]:
                    best = (t, (bs, op, ku, vw), err)
            gbps = n * k * 2 / (t_cub * 1e-6) / 1e9
            line = f"{n}x{k} M={m}: cublas {t_cub:7.1f} us ({gbps:5.0f} GB/s, err {e_cub:.2e})"
            if best:
                gb2 = n * k * 2 / (best[0] * 1e-6) / 1e9
                line += f" | skinny {best[0]:7.1f} us ({gb2:5.0f} GB/s, err {best[2]:.2e}) cfg {best[1]} x{t_cub/best[0]:.2f}"
            print(line, flush=True)
            results[f"{n}x{k}:{m}"] = {"cublas_us": t_cub, "skinny_us": best and best[0], "cfg": best and best[1]}
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
