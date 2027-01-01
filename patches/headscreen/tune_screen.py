"""[headscreen] per-stage times (one GPU, real rows). usage: tune_screen.py DUMP_DIR MODEL_DIR"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headscreen as H
from headscreen import triton
from safetensors import safe_open
D, MD = sys.argv[1:3]
dev = torch.device("cuda")
mp = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
with safe_open(f"{MD}/{mp['lm_head.weight']}", "pt") as f:
    w = f.get_slice("lm_head.weight")[:124160].to(dev).contiguous()
Hs = np.memmap(f"{D}/h.bin", dtype=np.int16, mode="r").reshape(-1, 2048)


def timeit(fn, it=100):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it): fn()
    b.record(); b.synchronize()
    return round(a.elapsed_time(b) * 1e3 / it, 1)


n, K = w.shape
s = H.Screen(w)
for m in (1, 3, 4, 6, 8, 32):
    x = torch.from_numpy(np.array(Hs[3000:3000 + m])).view(torch.bfloat16).to(dev)
    bm, nt = H._bm(m), s.n_tiles
    ub, tv = torch.empty((m, n), device=dev), torch.empty((m, nt), device=dev)
    k, tau, ids = torch.full((m,), 20, dtype=torch.int32, device=dev), torch.empty(m, device=dev), torch.empty(n, dtype=torch.int32, device=dev)
    cnt, out = torch.zeros(1, dtype=torch.int32, device=dev), torch.empty((m, H.K_MAX, 2), dtype=torch.int32, device=dev)
    def scr(bn=H.SBN, bk=H.SBK, nw=H.NW, ns=H.NS):
        t = triton.cdiv(n, bn)
        H._screen8_kernel[(t,)](x, s.q, s.s, s.r, ub, tv, m, n, K, K, t, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns)
    def flt():
        cnt.zero_(); H._filter_kernel[(triton.cdiv(n, 512),)](ub, tau, ids, cnt, m, n, BLOCK=512, num_warps=4)
    rv = torch.empty_like(ub)
    def rsc():
        H._rescore_kernel[(H._programs(dev),)](x, w, ids, cnt, rv, m, n, K, K, BM=bm, BN=H.BN, BK=H.BK, num_warps=H.NW, num_stages=H.NS)
    tk = lambda: H._tau_kernel[(m,)](tv, k, tau, nt, GROUPS=256, PER=4, num_warps=4)
    sel = lambda: H._select_kernel[(m,)](rv, ids, cnt, k, out, n, H.K_MAX, 0, KM=32, BLOCK=256, num_warps=4)
    scr(); tk(); flt(); rsc()
    r = {"screen": timeit(scr), "tau": timeit(tk), "filter + zero": timeit(flt), "rescore": timeit(rsc), "select": timeit(sel)}
    scr(); tk(); flt(); rsc()
    print(m, "rows", r, "survivors", cnt.item(), "| all", timeit(lambda: s.local_topk(x, k)), flush=True)
