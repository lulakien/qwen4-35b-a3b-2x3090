"""detalign vs stock moe_align_block_size: same layout/sets, route order inside segments, repeatable, timing.
usage (in the vLLM image, 1 GPU): python3 /k/test_detalign.py"""
import json, sys, torch
sys.path.insert(0, "/k")
import vllm._custom_ops as ops
import moe_align_block_size as D

dev = "cuda"
E, TOPK = 256, 8
ok_all = True


def stock(ids, bs, maxp):
    s = torch.empty(maxp, dtype=torch.int32, device=dev)
    e = torch.empty((maxp + bs - 1) // bs, dtype=torch.int32, device=dev)
    n = torch.empty(1, dtype=torch.int32, device=dev)
    ops.moe_align_block_size(ids, E, bs, s, e, n, None, None)
    return s, e, n


def det(ids, bs, maxp):
    s = torch.empty(maxp, dtype=torch.int32, device=dev)
    e = torch.empty((maxp + bs - 1) // bs, dtype=torch.int32, device=dev)
    n = torch.empty(1, dtype=torch.int32, device=dev)
    D._det_moe_align(ids, E, bs, s, e, n)
    return s, e, n


def timeit(fn, reps=200):
    for _ in range(10):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); a.record()
    for _ in range(reps):
        fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1000


for M in (1, 3, 9, 24, 27, 48, 256, 1024, 4096, 8192):
    for bs in (8, 16, 32, 64):
        torch.manual_seed(M * 100 + bs)
        # skewed realistic routing: distinct experts per token, popular experts more likely
        w = torch.rand(E, device=dev) ** 3 + 1e-3
        ids = torch.multinomial(w.expand(M, E), TOPK, replacement=False).to(torch.int32)
        numel = ids.numel()
        maxp = numel + E * (bs - 1)
        if numel < E:
            maxp = min(numel * bs, maxp)
        s0, e0, n0 = stock(ids, bs, maxp)
        s1, e1, n1 = det(ids, bs, maxp)
        t = int(n0.item())
        ok = int(n1.item()) == t and torch.equal(e0, e1) and torch.equal(s0[t:], s1[t:])
        same_sets = True
        sorted_ok = True
        ex0 = e0[: t // bs].repeat_interleave(bs)
        for x in ex0.unique().tolist():
            seg = ex0 == x
            if not torch.equal(s0[:t][seg].sort().values, s1[:t][seg].sort().values):
                same_sets = False
        # route order within each expert segment
        ex = e1[: t // bs].repeat_interleave(bs)
        valid = s1[:t] < numel
        key = ex.long() * (1 << 32) + s1[:t].long()
        kv = key[valid]
        sorted_ok = bool((kv[1:] > kv[:-1]).all()) if kv.numel() > 1 else True
        rep = all(torch.equal(det(ids, bs, maxp)[0], s1) for _ in range(20))
        good = ok and same_sets and sorted_ok and rep
        ok_all &= good
        r = {"M": M, "bs": bs, "numel": numel, "ntp": t, "layout_equal": ok, "same_sets": same_sets,
             "route_order": sorted_ok, "repeatable": rep,
             "stock_us": round(timeit(lambda: stock(ids, bs, maxp)), 2),
             "det_us": round(timeit(lambda: det(ids, bs, maxp)), 2)}
        if bs in (8, 64) or not good:
            print(json.dumps(r), flush=True)
print("ALL_OK" if ok_all else "FAILED")
