#!/usr/bin/env python3
"""Is the NCCL all-reduce bitwise repeatable at the sizes a short prefill uses?

The engine runs TP=2 with NCCL_P2P_DISABLE=1; a prefill step all-reduces
[num_tokens, 2048] bf16 (32 KB at 8 tokens, 48 KB at 12, 112 KB at 28).
Run 20 identical all-reduces per size on both ranks and compare.

  NCCL_P2P_DISABLE=1 python3 nccl_rep.py
"""

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ITERS = 20
SIZES = [(4, 2048), (8, 2048), (10, 2048), (12, 2048), (16, 2048), (28, 2048),
         (64, 2048), (1024, 2048), (12, 124160)]


def run(rank, world):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29517",
                            rank=rank, world_size=world)
    dev = torch.device(f"cuda:{rank}")
    for m, k in SIZES:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        outs = []
        for _ in range(ITERS):
            y = x.clone()
            dist.all_reduce(y)
            dist.barrier()
            outs.append(y)
        eq = all(torch.equal(outs[0], o) for o in outs[1:])
        md = max((outs[0].float() - o.float()).abs().max().item() for o in outs[1:])
        # also: is the result the exact fp32 sum of the two ranks' inputs?
        if rank == 0:
            import json
            print(json.dumps({"size": f"{m}x{k}", "nbytes": m * k * 2,
                              "equal": bool(eq), "maxdiff": float(md)}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(run, args=(2,), nprocs=2, join=True)
