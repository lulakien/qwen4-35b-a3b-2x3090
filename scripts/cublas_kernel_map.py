"""Which cuBLAS kernel (name, time) runs each Qwen4 per-rank dense shape at M tokens on this GPU.
Used to attribute decode-trace GEMM time to layers. Run inside the vLLM image on a free-ish GPU."""
import collections
import sys

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

SHAPES = {  # (N, K): what (per rank, TP2)
    (6144, 2048): "GDN in_proj qkv+z (if fused)", (4096, 2048): "GDN in_proj_qkv", (2048, 2048): "GDN z / out_proj / QSA o_proj",
    (32, 2048): "GDN in_proj b/a (fused)", (5248, 2048): "QSA qkv+indexer (guess)", (4608, 2048): "QSA qkv",
    (512, 2048): "shared expert gate_up", (2048, 256): "shared expert down", (272, 8192): "HC down+inject (padded)",
    (260, 8192): "HC down+inject", (8192, 256): "HC up", (256, 2048): "router", (124160, 2048): "lm_head",
    (1024, 2048): "MTP fc (col)", (2048, 4096): "MTP fc_? (K=4096)",
}


def main():
    ms = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,2").split(",")]
    torch.manual_seed(0)
    for (n, k), what in SHAPES.items():
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        for m in ms:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            for _ in range(5):
                F.linear(x, w)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(50):
                    F.linear(x, w)
                torch.cuda.synchronize()
            ks = collections.defaultdict(list)
            for e in p.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    ks[e.name].append(e.device_time)
            desc = "; ".join(f"{name[:70]} {sum(v)/50:.1f}us" for name, v in ks.items())
            tot = sum(sum(v) for v in ks.values()) / 50
            print(f"{n:6d}x{k:<5d} M={m:<2d} {tot:7.1f}us {n*k*2/tot/1e3:5.0f}GB/s | {what} | {desc}", flush=True)


if __name__ == "__main__":
    main()
