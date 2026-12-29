"""[lmpipe] head_gather (lm_head in S slices, all-gather overlapped) vs one GEMM + all-gather: bit-exactness of the
gather, max difference of the logits (the GEMM split may change summation order), stress mixed with the other
copy-engine calls, and timing. Run like test_ceag.py (flock /tmp/qwen4-gpu.lock), script name test_lmpipe.py."""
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
V, K = 124160, 2048
U = 64
PLANS = {"F": [24832] * 4 + [12416, 6208, 6208], "A": [99328, 18624, 6208], "B": [93120, 24832, 6208],
         "H": [93120, 21760, 7168, 2112], "I": [105536, 12416, 6208], "J": [86912, 24832, 12416],
         "K": [80704, 24832, 12416, 6208], "L": [99328, 12416, 12416], "M": [86912, 31040, 6208], "N": [74496, 43456, 6208]}


def timeit(fn, iters=100):
    for _ in range(5):
        fn()
    dist.barrier()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3 / iters


def worker(rank):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29574")
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=dev)
    names = [f"lmp_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        create_shm(names[0], CAP)
    dist.barrier()
    ce = CopyEngineAllReduce(names[0], rank, CAP, dev, pieces=10)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    g = torch.Generator(device=dev).manual_seed(5 + rank)
    W = (torch.randn((V, K), device=dev, generator=g) * 0.02).to(torch.bfloat16)
    gh = torch.Generator(device=dev).manual_seed(77)
    fails, rows = [], []

    def ref_fn(h):
        loc = torch.nn.functional.linear(h, W)
        return ce.all_gather(loc).movedim(0, 1).reshape(h.shape[0], 2 * V)

    if "PIECES" in os.environ:  # piece-size sweep
        for m in (3, 8):
            h = (torch.randn((m, K), device=dev, generator=gh) * 3).to(torch.bfloat16)
            for pc in map(int, os.environ["PIECES"].split(",")):
                ce.LMPIPE_PIECE = pc
                t = {k: round(timeit(lambda: ce.head_gather(h, W, pl)), 1) for k, pl in PLANS.items()}
                if rank == 0:
                    print("rows", m, "piece", pc, t, flush=True)
        ce.LMPIPE_PIECE = CopyEngineAllReduce.LMPIPE_PIECE
    for m in (1, 3, 4, 8, 16):
        h = (torch.randn((m, K), device=dev, generator=gh) * 3).to(torch.bfloat16)
        ref = ref_fn(h)
        exact = torch.cat([W[rank * 0:].float()], 0)  # this rank's shard in fp32
        fp = h.double() @ exact[:4096].double().t()
        t0 = timeit(lambda: ref_fn(h))
        tg = timeit(lambda: torch.nn.functional.linear(h, W))
        for s, pl in PLANS.items():
            got = ce.head_gather(h, W, pl)
            # exact gather check: both ranks must hold identical full logits, and our half must be our slices' GEMMs
            def gemms():
                lo, o = 0, []
                for n in pl:
                    o.append(torch.mm(h, W[lo:lo + n].t()))
                    lo += n
                return o
            loc = torch.cat(gemms(), 1)
            full = ce.all_gather(loc).movedim(0, 1).reshape(m, 2 * V)
            if not torch.equal(got, full):
                fails.append(f"m{m} s{s} gather")
            d = (got.float() - ref.float()).abs().max().item()
            e1 = (got[:, rank * V:rank * V + 4096].double() - fp).abs().max().item()
            e0 = (ref[:, rank * V:rank * V + 4096].double() - fp).abs().max().item()
            t = timeit(lambda: ce.head_gather(h, W, pl))
            tg = timeit(gemms)
            rows.append((m, s, t, t0, tg, d, torch.equal(got, ref), e1, e0))
    rnd = random.Random(3)
    h3 = (torch.randn((3, K), device=dev, generator=gh) * 3).to(torch.bfloat16)
    h8 = (torch.randn((8, K), device=dev, generator=gh) * 3).to(torch.bfloat16)
    big = torch.randn((4096, 2048), dtype=torch.bfloat16, device=dev, generator=g)
    rb = big.clone()
    dist.all_reduce(rb)
    r3, r8 = ce.head_gather(h3, W, PLANS['A']), ce.head_gather(h8, W, PLANS['K'])
    bad = torch.zeros((), dtype=torch.int64, device=dev)
    N = int(os.environ.get("STRESS", "4000"))
    for i in range(N):
        op = rnd.choice(["p3", "p8", "p3", "p8", "ar", "split"]) if i % 8 == 0 else rnd.choice(["p3", "p8"])
        if op == "p3":
            bad += (ce.head_gather(h3, W, PLANS['A']) != r3).sum()
        elif op == "p8":
            bad += (ce.head_gather(h8, W, PLANS['K']) != r8).sum()
        elif op == "ar":
            bad += (ce.all_reduce(big) != rb).sum()
        else:
            h1, h2 = ce.start(big[:2048]), ce.start(big[2048:])
            bad += (torch.cat([ce.finish(h1), ce.finish(h2)]) != rb).sum()
    if int(bad.item()):
        fails.append(f"stress {int(bad.item())}")
    ok = torch.tensor([0 if fails else 1], device=dev)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("| rows | slices | pipelined us | GEMM+ceAG us | slice GEMMs alone us | max abs diff vs 1 GEMM | bitwise | err vs fp64 new/old |")
        print("|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:.4f} | {r[6]} | {r[7]:.4f}/{r[8]:.4f} |")
        print(f"stress {N}:", "PASS" if not any("stress" in f for f in fails) else "FAIL")
        print("ALL", "PASS" if int(ok.item()) == 1 else "FAIL", fails or "", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2, join=True)
