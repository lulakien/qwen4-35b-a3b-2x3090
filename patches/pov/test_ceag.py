"""[ceAG] copy-engine all-gather in pov's cear.py (the file vLLM loads when pov is listed): bit-exactness vs NCCL's
all-gather for the target-logits shapes (general MTP-2: [3, 124160] bf16 = 745 KB per rank; agent DFlash2 k=7:
[8, 124160] = 1.99 MB), a stress loop interleaving gathers with split all-reduces (start/finish, the pov pattern)
and plain all-reduces, and timing vs NCCL.

Run (does not start vLLM; take /tmp/qwen4-gpu.lock):

  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
    -e VLLM_CE_ALLGATHER=1 -v /home/eren/ai/qwen4-35b-3090/patches/pov:/hostar:ro --entrypoint python3 \
    vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 /hostar/test_ceag.py
"""
import os
import random
import sys
import uuid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cear import CopyEngineAllReduce, create_shm  # noqa: E402

CAP = 64 << 20
SHAPES = [(1, 124160), (3, 124160), (4, 124160), (8, 124160), (16, 124160)]


def timeit(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3 / iters


def nccl_gather(x):
    out = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(out, x)
    return out


def worker(rank):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29573")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    dev = torch.device("cuda", rank)
    names = [f"ceag_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        create_shm(names[0], CAP)
    dist.barrier()
    ce = CopyEngineAllReduce(names[0], rank, CAP, dev, pieces=10)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    g = torch.Generator(device=dev).manual_seed(1234 + rank)
    fails = []
    rows = []
    for shp in SHAPES:
        x = torch.randn(shp, dtype=torch.bfloat16, device=dev, generator=g)
        ref = nccl_gather(x)
        got = ce.all_gather(x)
        if not torch.equal(got, ref):
            fails.append(f"gather {shp}")
        t_ce = timeit(lambda: ce.all_gather(x))
        t_nc = timeit(lambda: nccl_gather(x))
        rows.append((shp, x.numel() * 2, t_ce, t_nc))
    # stress: gathers between split all-reduces (pov start/finish) and plain all-reduces, random order agreed by seed
    rnd = random.Random(7)
    ops = [rnd.choice(["g3", "g8", "ar", "split"]) for _ in range(300)]
    xs = {k: torch.randn(s, dtype=torch.bfloat16, device=dev, generator=g)
          for k, s in (("g3", (3, 124160)), ("g8", (8, 124160)), ("ar", (4096, 2048)))}
    refs = {"g3": nccl_gather(xs["g3"]), "g8": nccl_gather(xs["g8"])}
    r_ar = xs["ar"].clone()
    dist.all_reduce(r_ar)
    a1, a2 = xs["ar"][:2048].contiguous(), xs["ar"][2048:].contiguous()
    for op in ops:
        if op in ("g3", "g8"):
            if not torch.equal(ce.all_gather(xs[op]), refs[op]):
                fails.append(f"stress {op}")
        elif op == "ar":
            if not torch.equal(ce.all_reduce(xs["ar"]), r_ar):
                fails.append("stress ar")
        else:
            h1 = ce.start(a1)
            h2 = ce.start(a2)
            o = torch.cat([ce.finish(h1), ce.finish(h2)])
            if not torch.equal(o, r_ar):
                fails.append("stress split")
    torch.cuda.synchronize()
    ok = torch.tensor([0 if fails else 1], device=dev)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("| shape | bytes/rank | ceAG us | NCCL us |")
        print("|---|---|---|---|")
        for shp, nb, a, b in rows:
            print(f"| {shp} | {nb} | {a:.1f} | {b:.1f} |")
        print(f"stress (300 mixed ops): {'PASS' if not any(f.startswith('stress') for f in fails) else 'FAIL'}")
        print("ALL", "PASS" if int(ok.item()) == 1 else "FAIL", fails or "", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2, join=True)
