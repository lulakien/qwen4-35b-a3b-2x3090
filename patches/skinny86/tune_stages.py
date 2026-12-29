"""Second tuning pass over the int8 GEMV plans: pipelining depth (num_stages 2-6) with BN/BK/split around the current
plan. Two rounds; the finalists are re-timed interleaved with the current plan. usage: tune_stages.py SHAPES MS"""
import itertools, json, sys, torch
sys.path.insert(0, "/s")
import skinny86 as S
from tune_skinny86 import graph_time
import w8_gemm as W8
dev = "cuda"
for sh in sys.argv[1].split(","):
    n, k = map(int, sh.split("x"))
    copies = max(2, min(24, (96 << 20) // (n * k) + 1))
    qs = [torch.randint(-127, 128, (n, k), dtype=torch.int8, device=dev) for _ in range(copies)]
    sc = torch.rand(n, device=dev) * 1e-3
    for m in map(int, sys.argv[2].split(",")):
        x = torch.randn(m, k, device=dev).to(torch.bfloat16)
        cur = S.plan_for(6144 if n == 6176 else n, k, m, S.PLANS_W8) or (64, 128, 2, 4, 3)
        t = lambda c: graph_time(lambda i: S.skinny_gemm(x, qs[i % copies], c, scale=sc), max(copies, 24))
        res = {}
        for bn, bk, sk, nw, ns in itertools.product([32, 64, 128] if n >= 2048 else [8, 16, 32, 64], [64, 128, 256],
                                                     sorted({max(1, cur[2] // 2), cur[2], cur[2] * 2}), [2, 4], [2, 3, 4, 5, 6]):
            progs = -(-n // bn) * sk
            if k % (sk * bk) or not 64 <= progs <= 400 or k // sk // bk < ns - 1 and ns > 2 or (nw == 2 and bk == 256 and bn >= 64):
                continue
            try:
                res[(bn, bk, sk, nw, ns)] = t((bn, bk, sk, nw, ns))
            except Exception as e:
                pass
        top = sorted(res, key=res.get)[:4]
        fin = {c: [] for c in [cur] + [c for c in top if c != cur]}
        for _ in range(3):
            for c in fin:
                fin[c].append(t(c))
        ref = S.skinny_gemm(x, qs[0], cur, scale=sc)
        print(json.dumps(dict(shape=sh, M=m, cur=[cur, round(min(fin[cur]), 2)],
              best=[[c, round(min(v), 2), torch.equal(ref, S.skinny_gemm(x, qs[0], c, scale=sc))] for c, v in fin.items() if c != cur])), flush=True)
