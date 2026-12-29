"""[hcsp] cear.py start_rs/finish_rs + start_ag/finish_ag vs NCCL's all-reduce: bit-exactness, uneven row shares,
producer/consumer on two streams, 2,000 mixed calls (slot credits), and timing. Run like test_ceag.py:
  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
    -v $PWD/patches/pov:/hostar:ro --entrypoint python3 $IMAGE /hostar/test_cesp.py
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
    H = torch.cuda.Stream(dev, priority=-1)
    S = torch.cuda.current_stream(dev)

    def split(n, k):
        h = ((0, k), (k, n))
        return h[rank], h[1 - rank]

    def ref_ar(x):
        r = x.clone()
        dist.all_reduce(r)
        return r

    def rs_ag(x, own, peer):
        """all-reduce(x) as reduce-scatter (finished on H) + all-gather (finished on S)"""
        h = ce.start_rs(x, own, peer)
        with torch.cuda.stream(H):
            mine, keep = ce.finish_rs(h)
            out = torch.empty_like(x)
            out[own[0]:own[1]].copy_(mine)
            h2 = ce.start_ag(out, own, peer, keep)
        out = ce.finish_ag(h2)[0]
        out.record_stream(S)  # the test does not follow with a start_rs
        out.record_stream(ce.send_stream)
        return out

    def fin_ag(h):
        out = ce.finish_ag(h)[0]
        out.record_stream(S)
        out.record_stream(ce.send_stream)
        return out

    fails = 0
    for n, k in ((3840, 1920), (3776, 1920), (3840, 2304), (3776, 1536), (513, 300), (4096, 2048)):
        x = torch.randn(n, 2048, dtype=torch.bfloat16, device=dev, generator=g)
        r = ref_ar(x)
        keep = x.clone()
        fails += not torch.equal(rs_ag(x, *split(n, k)), r)
        fails += not torch.equal(x, keep)
    rnd = random.Random(3)
    pool = [torch.randn(n, 2048, dtype=torch.bfloat16, device=dev, generator=g) for n in (3840, 3776, 700)]
    refs = [ref_ar(x) for x in pool]
    pend, bad = [], torch.zeros((), device=dev, dtype=torch.int64)
    for it in range(2000):
        j = rnd.randrange(3)
        n = pool[j].shape[0]
        kind = rnd.randrange(4)
        if kind == 0:
            pend.append((j, None, ce.start(pool[j].clone())))
        elif kind == 1:
            bad += (ce.all_reduce(pool[j].clone()) != refs[j]).any()
        else:
            own, peer = split(n, rnd.choice((n // 2, n // 3)))
            h = ce.start_rs(pool[j].clone(), own, peer)
            with torch.cuda.stream(H):
                mine, keep = ce.finish_rs(h)
                out = torch.empty_like(pool[j])
                out[own[0]:own[1]].copy_(mine)
                pend.append((j, 1, ce.start_ag(out, own, peer, keep)))
        while len(pend) > rnd.randrange(4):
            j, k, h = pend.pop(0)
            bad += ((ce.finish(h) if k is None else fin_ag(h)) != refs[j]).any()
    for j, k, h in pend:
        bad += ((ce.finish(h) if k is None else fin_ag(h)) != refs[j]).any()
    fails += int(bad)
    x = pool[0]
    t_ar = timeit(lambda: ce.all_reduce(x))
    own, peer = split(3840, 1920)
    t_ra = timeit(lambda: rs_ag(x, own, peer))
    print(f"rank {rank}: fails={fails}  15.7 MB all-reduce {t_ar:.0f} us, reduce-scatter + all-gather {t_ra:.0f} us", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2)
