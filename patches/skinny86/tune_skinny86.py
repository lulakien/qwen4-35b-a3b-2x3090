"""Tune skinny86 launch configs per (N, K, M) on this GPU against cuBLAS (F.linear); write plans_sm86.json with
the configs that beat cuBLAS by >= MIN_GAIN, plus a report. Weights rotate through enough copies to defeat L2
(as in the model, where every layer's weights are distinct). Timings are CUDA-graph replays.

usage (inside the vLLM image): python3 tune_skinny86.py [--shapes NxK,...] [--ms 1,2,...] [--out plans_sm86.json]
"""
import argparse
import itertools
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skinny86 import skinny_gemm  # noqa: E402

# per-rank (N, K) of Qwen4-35B-A3B at TP2 (hidden 2048)
DEFAULT_SHAPES = ("6144x2048,32x2048,2048x2048,5248x2048,272x8192,8192x256,512x2048,2048x256,256x2048,"
                  "1024x2048,124160x2048")


def graph_time(fn, reps):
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
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3 / reps)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=DEFAULT_SHAPES)
    ap.add_argument("--ms", default="1,2,4,8,16")
    ap.add_argument("--min-gain", type=float, default=1.05)
    ap.add_argument("--out", default=None)
    ap.add_argument("--w8", action="store_true",
                    help="int8 weights + per-channel scale; baseline = w8_gemm.w8_gemm; writes plans_w8_sm86.json")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    a.out = a.out or os.path.join(here, "plans_w8_sm86.json" if a.w8 else "plans_sm86.json")
    if a.w8:
        import w8_gemm as W8
    torch.manual_seed(0)
    plans, report = {}, []
    grid = list(itertools.product([16, 32, 64, 128], [64, 128, 256], [1, 2, 4, 8, 16], [2, 4], [2, 3]))
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for sh in a.shapes.split(","):
        n, k = map(int, sh.split("x"))
        nbytes = n * k * (1 if a.w8 else 2)
        copies = max(1, min(16, (64 << 20) // nbytes + 1))
        ws = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(copies)]
        qs = [W8.quantize(w) for w in ws] if a.w8 else None
        reps = max(copies, 32)
        for m in map(int, a.ms.split(",")):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            if a.w8:
                ref = x.float() @ W8.dequant(*qs[0]).float().t()
                err_cub = (W8.w8_gemm(x, *qs[0]).float() - ref).abs().max().item()
                t_cub = graph_time(lambda i: W8.w8_gemm(x, *qs[i % copies]), reps)
            else:
                ref = x.float() @ ws[0].float().t()
                err_cub = (F.linear(x, ws[0]).float() - ref).abs().max().item()
                t_cub = graph_time(lambda i: F.linear(x, ws[i % copies]), reps)
            best = None
            for bn, bk, sk, nw, ns in grid:
                programs = -(-n // bn) * sk
                lo = min(sms, -(-n // 16) * min(16, k // 64))
                if bk * sk > k or (k // bk) < sk or (n < bn // 2 and bn > 16) or not lo <= programs <= 16 * sms:
                    continue
                cfg = (bn, bk, sk, nw, ns)
                try:
                    if a.w8:
                        y = skinny_gemm(x, qs[0][0], cfg, scale=qs[0][1])
                    else:
                        y = skinny_gemm(x, ws[0], cfg)
                    err = (y.float() - ref).abs().max().item()
                    if err > 2 * err_cub + 1e-3:
                        continue
                    if a.w8:
                        t = graph_time(lambda i: skinny_gemm(x, qs[i % copies][0], cfg, scale=qs[i % copies][1]),
                                       reps)
                    else:
                        t = graph_time(lambda i: skinny_gemm(x, ws[i % copies], cfg), reps)
                except Exception:
                    continue
                if best is None or t < best[0]:
                    best = (t, cfg, err)
            gain = t_cub / best[0] if best else 0
            row = {"shape": sh, "m": m, "cublas_us": round(t_cub, 2), "cublas_gbps": round(nbytes / t_cub / 1e3),
                   "skinny_us": best and round(best[0], 2), "skinny_gbps": best and round(nbytes / best[0] / 1e3),
                   "cfg": best and best[1], "gain": round(gain, 3), "err": best and best[2], "err_cublas": err_cub}
            report.append(row)
            print(json.dumps(row), flush=True)
            plans.setdefault(sh, {})[str(m)] = list(best[1]) if best and gain >= a.min_gain else None
        del ws
        torch.cuda.empty_cache()
    json.dump(plans, open(a.out, "w"), indent=1)
    json.dump(report, open(a.out.replace(".json", "_report.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
