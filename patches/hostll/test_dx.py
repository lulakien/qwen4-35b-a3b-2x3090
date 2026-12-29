"""[hostdx] dense checksummed all-reduce / all-gather: bit-exactness vs NCCL for every dtype and size, a long mixed
stress run with data that changes every call and random per-rank delays, and latency vs the LL and raw paths.

  scripts/gpu_test.sh hostll test_dx.py [-e STRESS=20000 -e GRAPH_REPLAYS=200]
(= docker run of the pinned image with this directory at /hostar, two GPUs, --ipc=host, NCCL_P2P_DISABLE=1, under
flock /tmp/qwen4-gpu.lock)."""
import os
import random
import sys
import time
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384")
os.environ.setdefault("HOSTAR_LL_BLOCKS", "8")
os.environ.setdefault("HOSTAR_LL_THREADS", "128")
os.environ.setdefault("HOSTAR_DX_MAX_BYTES", "524288")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostar as H  # noqa: E402

CAP = 512 << 10
STRESS = int(os.environ.get("STRESS", "20000"))
REPLAYS = int(os.environ.get("GRAPH_REPLAYS", "200"))


def med(g, iters=400):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for a, b in ev:
        a.record(); g(); b.record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return t[iters // 2]


def run(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    names = [f"hdx_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        H.create_shm(names[0], CAP)
    dist.barrier()
    ar = H.HostAllReduce(names[0], rank, CAP, dev, blocks=4)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    gen = torch.Generator(device=dev).manual_seed(99 + rank)
    fails = []

    def mode(m):  # which path all_reduce / all_gather take
        H.DX_MIN = 0 if m == "dx" else 1 << 30
        ar.ll_max = H.LL_MAX if m == "ll" else 0

    def rnd_t(n, dt):
        if dt == torch.int8:
            return torch.randint(-128, 128, (n,), dtype=dt, device=dev, generator=gen)
        return (torch.randn(n, device=dev, generator=gen) * 8).to(dt)

    def refs(x, gather):
        if gather:
            r = torch.empty(2 * x.numel(), dtype=x.dtype, device=dev)
            dist.all_gather_into_tensor(r, x)
            return r
        r = x.clone()
        dist.all_reduce(r)
        return r

    # 1. every dtype, sizes 16 B .. 512 KB including partial last chunks, eager and in a graph
    mode("dx")
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.int8):
        es = torch.empty(0, dtype=dt).element_size()
        for nb in (16, 32, 496, 512, 528, 4096, 6144, 12288, 12304, 16384, 32768, 33024, 65536, 98352, 262144, 524288):
            for gather in (False, True):
                x = rnd_t(nb // es, dt)
                ref = refs(x, gather)
                fn = (lambda: ar.all_gather(x)) if gather else (lambda: ar.all_reduce(x))
                a = fn()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    o = fn()
                ok = torch.equal(a, ref)
                for _ in range(3):
                    o.zero_(); g.replay()
                    ok = ok and torch.equal(o, ref)
                if not ok:
                    fails.append(f"exact {dt} {nb} gather={gather}")
    # 2. stress: K input versions per size, a shared random call order over all paths, per-rank random delays
    K = 6
    sizes = [2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304]
    pool = {(nb, k, gt): None for nb in sizes for k in range(K) for gt in (False, True)}
    for key in pool:
        x = rnd_t(key[0] // 2, torch.bfloat16)
        pool[key] = (x, refs(x, key[2]))
    b8 = [rnd_t(24576, torch.int8) for _ in range(K)]
    r8 = [refs(x, False) for x in b8]
    shared, own = random.Random(5), random.Random(1000 + rank)
    noise = torch.randn((1024, 1024), device=dev)
    bad = torch.zeros((), dtype=torch.int64, device=dev)

    def call(i):
        nonlocal bad
        r = shared.random()
        nb, k, gt = shared.choice(sizes), shared.randrange(K), shared.random() < 0.25
        if own.random() < 0.3:  # rank-local compute of random length: arrival skew
            n = own.choice([64, 256, 1024])
            noise[:n, :n] @ noise[:n, :n]
        if r < 0.05:
            mode("dx")
            bad += (ar.all_reduce(b8[k]) != r8[k]).sum()
            return
        mode("dx" if r < 0.75 else "ll" if r < 0.9 else "raw")
        x, ref = pool[(nb, k, gt)]
        out = ar.all_gather(x) if gt else ar.all_reduce(x)
        bad += (out != ref).sum()

    t0 = time.time()
    for i in range(STRESS):
        call(i)
        if i % 2000 == 1999:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    n_bad = int(bad.item())
    if n_bad:
        fails.append(f"stress eager: {n_bad} wrong elements")
    # 3. the same mix inside CUDA graphs (no host gaps), inputs rotated between replays
    bad.zero_()
    n_graph = 0
    for gi in range(4):
        cur = {(nb, gt): (torch.empty_like(pool[(nb, 0, gt)][0]), torch.empty_like(pool[(nb, 0, gt)][1]))
               for nb in sizes for gt in (False, True)}
        ops = [(shared.choice(sizes), shared.random() < 0.2, shared.random()) for _ in range(150)]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for nb, gt, r in ops:
                if own.random() < 0.3:
                    n = own.choice([64, 256])
                    noise[:n, :n] @ noise[:n, :n]
                mode("dx" if r < 0.7 else "ll" if r < 0.9 else "raw")
                x, ref = cur[(nb, gt)]
                out = ar.all_gather(x) if gt else ar.all_reduce(x)
                bad += (out != ref).sum()
        for rep in range(REPLAYS):
            for (nb, gt), (x, ref) in cur.items():
                src = pool[(nb, shared.randrange(K), gt)]
                x.copy_(src[0]); ref.copy_(src[1])
            g.replay()
            n_graph += len(ops)
        torch.cuda.synchronize()
        del g
    if int(bad.item()):
        fails.append(f"stress graph: {int(bad.item())} wrong elements")
    dt_s = time.time() - t0
    # 4. latency in a graph (one call per graph, like the older tests)
    rows = []
    for nb in (4096, 12288, 32768, 65536, 98304):
        row = [f"{nb // 1024} KB"]
        for m, gt in (("ll", False), ("raw", False), ("dx", False), ("raw", True), ("dx", True)):
            mode(m)
            x, ref = pool.get((nb, 0, gt))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    out = ar.all_gather(x) if gt else ar.all_reduce(x)
            dist.barrier()
            row.append(f"{med(g.replay, 100) / 20:.2f}")
        rows.append(row)
    ok = torch.tensor([0 if fails else 1], device=dev)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    print(f"[rank{rank}] failures: {fails or 'none'}", flush=True)
    dist.barrier()
    if rank == 0:
        print("| size | AR ll/raw(>16K) | AR raw | AR dx | AG raw | AG dx |  (us per call, 20 in a graph)\n|---|---|---|---|---|---|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
        print(f"stress: {STRESS} eager + {n_graph} in-graph calls in {dt_s:.0f} s:",
              "FAIL" if any("stress" in f for f in fails) else "PASS")
        print("ALL", "PASS" if int(ok.item()) else "FAIL", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29547), nprocs=2, join=True)
