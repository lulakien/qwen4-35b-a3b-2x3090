"""[hostam] one-launch vocab-parallel argmax vs all-gather + argmax: same token for random, tied, NaN and all -inf rows,
stress with changing data, graph replay, latency.  scripts/gpu_test.sh hostll test_am.py"""
import os
import random
import sys
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384")
os.environ.setdefault("HOSTAR_DX_MAX_BYTES", "131072")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostar as H  # noqa: E402

N = 49176


def run(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    names = [f"ham_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        H.create_shm(names[0], 256 << 10)
    dist.barrier()
    ar = H.HostAllReduce(names[0], rank, 256 << 10, dev, blocks=4)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    ids = torch.sort(torch.randperm(248320, generator=torch.Generator().manual_seed(1))[:2 * N])[0].to(dev)
    gen = torch.Generator(device=dev).manual_seed(rank)
    fails = []

    def ref(x):
        g = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=dev)
        dist.all_gather_into_tensor(g, x)
        g = g.movedim(0, 1).reshape(x.shape[0], -1).float()
        g = torch.where(g.isnan(), float("-inf"), g)
        first = (g == g.max(dim=1, keepdim=True)[0]).to(torch.int8).argmax(dim=1)  # first maximum
        return ids[first]

    def ref_topk(x, k):  # (value desc, column asc)
        g = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=dev)
        dist.all_gather_into_tensor(g, x)
        g = g.movedim(0, 1).reshape(x.shape[0], -1)
        f = torch.where(g.isnan(), float("-inf"), g.float())
        v, i = torch.sort(f, dim=1, descending=True, stable=True)
        return ids[i[:, :k]], v[:, :k].to(torch.bfloat16)

    pool, tk_pool = [], []
    for i in range(24):
        m = (1, 1, 2, 4, 8)[i % 5]
        x = (torch.randn((m, N), device=dev, generator=gen) * 3).to(torch.bfloat16)
        if i % 4 == 1:
            x = (x / 4).round()      # many ties at the maximum
        if i % 4 == 2:
            x[:, 5::97] = float("nan")
        if i % 4 == 3:
            x = -x.abs() - 1         # all negative
        if i == 23:
            x.fill_(float("-inf"))
        pool.append((x, ref(x)))
        if not torch.equal(ar.argmax_ids(x, ids), pool[-1][1]):
            fails.append(f"case {i}")
        if i != 23 and i % 4 != 1:  # not with thousands of ties at the threshold (candidate list overflow)
            for k in (16, 5):
                a, b = ar.topk_ids(x, ids, k)
                ra, rb = ref_topk(x, k)
                if not (torch.equal(a, ra) and torch.equal(b, rb)):
                    fails.append(f"topk {i} k{k}")
            tk_pool.append((x, *ref_topk(x, 16)))
    rnd, own = random.Random(3), random.Random(50 + rank)
    noise = torch.randn((512, 512), device=dev)
    bad = torch.zeros((), dtype=torch.int64, device=dev)
    ar_x = torch.randn(6144, device=dev, generator=gen).to(torch.bfloat16)
    ar_r = ar_x.clone(); dist.all_reduce(ar_r)
    for i in range(int(os.environ.get("STRESS", "20000"))):
        x, r = pool[rnd.randrange(24)]
        if own.random() < 0.3:
            noise @ noise
        bad += (ar.argmax_ids(x, ids) != r).sum()
        if rnd.random() < 0.3:
            x, ra, rb = rnd.choice(tk_pool)
            a, b = ar.topk_ids(x, ids, 16)
            bad += (a != ra).sum() + (b != rb).sum()
        if rnd.random() < 0.3:
            bad += (ar.all_reduce(ar_x) != ar_r).sum()
        if i % 2000 == 0:
            torch.cuda.synchronize()
    x = pool[0][0]
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        for _ in range(20):
            o = ar.argmax_ids(x, ids)
            bad += (o != pool[0][1]).sum()
    with torch.cuda.graph(g2):
        for _ in range(20):
            full = x.new_full((1, 248320), float("-inf"))
            full[:, ids] = ar.all_gather(x).reshape(1, -1)
            o2 = full.argmax(dim=-1)
            bad += (o2 != pool[0][1]).sum()
    x7 = torch.randn((7, N), device=dev, generator=gen).to(torch.bfloat16)
    g3, g4 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g3):
        for _ in range(20):
            ar.topk_ids(x7, ids, 16)
    try:
        from flashinfer import top_k
        with torch.cuda.graph(g4):
            for _ in range(20):
                v, i = top_k(x7, 16, sorted=True, deterministic=True)
                v, i = ar.all_gather(v.contiguous()), ar.all_gather(i.to(torch.int64).contiguous())
                v, sel = top_k(v.reshape(2, 7, 16).movedim(0, 1).reshape(7, 32), 16, sorted=True, deterministic=True)
                ids[i.reshape(2, 7, 16).movedim(0, 1).reshape(7, 32).gather(-1, sel.to(torch.int64))]
    except Exception as e:
        print("flashinfer timing skipped", e); g4 = g3
    t = []
    for g in (g1, g2, g3, g4):
        ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(100)]
        dist.barrier()
        for a, b in ev:
            a.record(); g.replay(); b.record()
        torch.cuda.synchronize()
        t.append(sorted(a.elapsed_time(b) * 50 for a, b in ev)[50])
    if int(bad.item()):
        fails.append(f"stress {int(bad.item())}")
    print(f"[rank{rank}] {'PASS' if not fails else fails}  us/call incl. compare: hostam {t[0]:.2f}, gather+fill+argmax {t[1]:.2f}; topk [7 rows] hosttk {t[2]:.2f}, flashinfer+gathers {t[3]:.2f}", flush=True)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29549), nprocs=2, join=True)
