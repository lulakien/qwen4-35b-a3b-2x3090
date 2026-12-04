"""2-rank NCCL all-reduce bandwidth on this box (no P2P), bf16, eager; run under different NCCL_* env.
usage (in the vLLM image): python3 nccl_ar_bench.py [sizes_MB...]"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, sizes):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29533")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    for mb in sizes:
        n = int(mb * (1 << 20)) // 2
        x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        for _ in range(5):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        iters = 50 if mb >= 1 else 500
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(iters):
            dist.all_reduce(x)
        b.record()
        torch.cuda.synchronize()
        us = a.elapsed_time(b) * 1e3 / iters
        if rank == 0:
            print(f"{mb:8.3f} MB  {us:9.1f} us  {mb * (1 << 20) / us / 1e3:6.2f} GB/s(algbw)", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    sizes = [float(s) for s in sys.argv[1:]] or [0.004, 0.032, 0.5, 2, 4.5, 8, 32]
    if os.environ.get("SHOW_ENV"):
        print({k: v for k, v in os.environ.items() if k.startswith("NCCL_")})
    mp.spawn(worker, args=(sizes,), nprocs=2)
