"""[headscreen] one GPU: screened k best vs the full head (same kernel code, all rows), per shard.
real rows from a dump, adversarial near-ties, worst cases, rounding constants, timings.
usage: test_headscreen.py DUMP_DIR MODEL_DIR [rows=102400]"""
import json, sys, time, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headscreen as H
from safetensors import safe_open

D, MD = sys.argv[1], sys.argv[2]
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 102400
BITS = [int(b) for b in (sys.argv[4] if len(sys.argv) > 4 else "8").split(",")]
dev = torch.device("cuda")
mp = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
with safe_open(f"{MD}/{mp['lm_head.weight']}", "pt") as f:
    W = f.get_tensor("lm_head.weight")
V, K = W.shape
S = V // 2
Hs = np.memmap(f"{D}/h.bin", dtype=np.int16, mode="r").reshape(-1, K)


def rows(a, b):
    return torch.from_numpy(np.array(Hs[a:b])).view(torch.bfloat16).to(dev)


ref_topk = H.best_keys


def got_keys(c, off):
    """local_topk output -> the same int64 keys, -2^62 for empty slots"""
    v, i = c[..., 0], c[..., 1]
    b = torch.where(v < 0, v ^ 0x7FFFFFFF, v).long()
    return torch.where(i > 0, (b << 20) - (i - 1 - off).long(), torch.full_like(b, -1 << 62))


def compare(scr, w, x, ks, tag, stats):
    """ks int32 [M]; returns number of wrong rows"""
    full = H.full_head(x, w)
    c = scr.local_topk(x, ks)
    g, r = got_keys(c, scr.offset), ref_topk(full, H.K_MAX)
    m = torch.arange(H.K_MAX, device=dev)[None] < ks[:, None]
    bad = ((g != r) & m).any(1) | ((g != -1 << 62) & ~m).any(1)
    n = scr.survivors.item()
    stats.setdefault(tag, []).append(n)
    return int(bad.sum())


def timeit(fn, it=60):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it):
        fn()
    b.record(); b.synchronize()
    return a.elapsed_time(b) * 1e3 / it


w = W[:S].to(dev).contiguous()
fails = 0
# 1. a token's exact value must not depend on batch size, position or neighbours (full vs rescoring use the same tile code)
x = rows(50000, 50064)
f64 = H.full_head(x, w)
for m in (1, 3, 8, 16, 17, 32):
    bad = sum(int((H.full_head(x[a:a + m], w) != f64[a:a + m]).sum()) for a in range(0, 64 - m + 1, m))
    fails += bad > 0
    print(f"full head, {m} rows at a time vs 64: {bad} different values", flush=True)
cub = torch.cat([torch.mm(x[a:a + 8], w.t()) for a in range(0, 64, 8)])
d = (cub != f64)
print(f"vs cuBLAS (8 rows): {int(d.sum())} of {d.numel()} bf16 logits differ, argmax differs in "
      f"{(cub.float().argmax(1) != f64.float().argmax(1)).sum().item()}/64 rows")
print("K_MAX", H.K_MAX, "RHO", H.RHO)
for bits in BITS:
    t0 = time.time()
    scr = H.Screen(w)
    torch.cuda.synchronize()
    print(f"== {bits} bits: {scr.bytes()/2**20:.0f} MiB, built in {time.time()-t0:.1f} s, r p50 {scr.r.median().item():.5f} max {scr.r.max().item():.5f}")
    k20 = torch.full((64,), 20, dtype=torch.int32, device=dev)
    for m in (1, 3, 8, 16, 32):
        x = rows(1000, 1000 + m)
        u = torch.stack([scr.local_topk(x, k20[:m])] * 2); n = scr.survivors.item()
        full_t = timeit(lambda: H.full_head(x, w)); cub_t = timeit(lambda: torch.mm(x, w.t()))
        tt = timeit(lambda: scr.local_topk(x, k20[:m])); ts = timeit(lambda: H.scatter(u, V))
        print(f"  {m:2d} rows: screen+rescore {tt:6.1f} us, scatter {ts:5.1f}, full head {full_t:6.1f}, cuBLAS {cub_t:6.1f}, survivors {n}", flush=True)
    # 3. screened value vs the true bound pieces: |screen - q.h| and |exact - w.h| in fp64, relative to |w||h|
    x = rows(70000, 70016); nt = scr.n_tiles
    ub = torch.empty((16, S), dtype=torch.float32, device=dev)
    tv = torch.empty((16, nt), device=dev)
    H._screen8_kernel[(nt,)](x, scr.q, scr.s, scr.r, ub, tv, 16, S, K, K, nt, BM=16, BN=H.SBN, BK=H.SBK, num_warps=H.NW, num_stages=H.NS)
    ub = ub.double()
    hn = x.double().norm(dim=1)
    tru = torch.cat([x.double() @ w[a:a + 8192].double().T for a in range(0, S, 8192)], 1)
    slack = (ub - tru) / (scr.r.double()[None] * hn[:, None])
    print(f"  (ub - w.h) / (r|h|): min {slack.min().item():.4f} max {slack.max().item():.4f} (must stay in 0..2; 1 = no error at all)")
    fails += slack.min().item() <= 0 or slack.max().item() >= 2
    fu = H.full_head(x, w).double()
    half = torch.exp2(torch.floor(torch.log2(tru.abs().clamp_min(1e-30))) - 7) / 2 * (1 + 1e-9)
    ex = ((fu - tru).abs() - half).amax(1) / hn / 2 ** -23  # what is left after the rounding to bf16, in units of 2^-23 |h|
    print(f"  exact path: error beyond the bf16 rounding <= {ex.max().item():.2f} x 2^-23 |h| (bound: {H.RHO * 2**23 * w.float().norm(dim=1).min().item():.0f} x)")
    # 4. real rows, both shards, k = 20 / mixed k / greedy, calls of 8, 24, 32 rows
    for sh in range(2):
        ww = w if sh == 0 else W[S:].to(dev).contiguous()
        sc = scr if sh == 0 else H.Screen(ww)
        bad, stats, t0, n, i = 0, {}, time.time(), 0, 0
        gen = torch.Generator(device=dev).manual_seed(sh)
        while n < ROWS // 2:
            m = (8, 32, 24, 3, 8, 32, 1, 64)[i % 8]
            a = (sh * 97 + n * 2) % (len(Hs) - 64)
            ks = k20[:m] if i % 4 else torch.randint(1, 21, (m,), device=dev, generator=gen, dtype=torch.int32)
            bad += compare(sc, ww, rows(a, a + m), ks, m, stats)
            n += m; i += 1
        fails += bad
        print(f"  shard {sh}: {n} real rows, {bad} wrong; survivors per call p50/max " +
              ", ".join(f"{m}r {int(np.median(s))}/{max(s)}" for m, s in sorted(stats.items())) + f" ({time.time()-t0:.0f} s)", flush=True)
        if sh:
            del sc, ww
    # 5. adversarial: clusters of (nearly) equal rows around real top tokens, one-ulp weight changes, ties at the cut
    g = torch.Generator(device=dev).manual_seed(5)
    bad, stats, n = 0, {}, 0
    for rep in range(6):
        w2 = w.clone()
        x = rows(20000 + rep * 4096, 20000 + rep * 4096 + 2048)
        top = H.full_head(x[::64], w).float().topk(4, dim=1).indices.reshape(-1).unique()
        dst = torch.randperm(S, device=dev, generator=g)[:len(top) * 64].reshape(len(top), 64)
        for t, ds in zip(top.tolist(), dst):
            c = w[t][None].repeat(64, 1)
            if rep % 3 != 0:  # a few weights moved by one bf16 ulp
                j = torch.randint(0, K, (64, 1 + 7 * (rep % 3 - 1)), device=dev, generator=g)
                bits_ = c.view(torch.int16).clone()
                bits_.scatter_add_(1, j, torch.randint(0, 2, j.shape, device=dev, generator=g, dtype=torch.int16) * 2 - 1)
                c = bits_.view(torch.bfloat16)
                c = torch.where(c.isfinite(), c, w[t][None])
            w2[ds] = c
        s2 = H.Screen(w2)
        for a in range(0, 2048, 32):
            ks = torch.randint(1, 21, (32,), device=dev, generator=g, dtype=torch.int32)
            bad += compare(s2, w2, x[a:a + 32], ks, rep, stats); n += 32
        del s2, w2
    fails += bad
    print(f"  adversarial clusters: {n} rows, {bad} wrong; survivors per call p50/max " + ", ".join(f"{int(np.median(s))}/{max(s)}" for s in stats.values()), flush=True)
    # 6. hostile inputs: zero, constant, random, huge, tiny, one-hot rows (the bound must give up, not lie)
    xs = {"zero": torch.zeros(8, K), "ones": torch.ones(8, K), "randn": torch.randn(8, K) * 3, "huge": torch.randn(8, K) * 1e15,
          "tiny": torch.randn(8, K) * 1e-30, "onehot": torch.eye(8, K) * 50, "minus": -rows(5000, 5008).float().cpu()}
    for name, x in xs.items():
        st = {}
        b = compare(scr, w, x.to(torch.bfloat16).to(dev), k20[:8], name, st)
        fails += b
        print(f"  {name}: {b} wrong, survivors {st[name][0]}")
    x = xs["zero"].to(torch.bfloat16).to(dev)
    print(f"  worst case (every row survives): {timeit(lambda: scr.local_topk(x, k20[:8]), 10):.0f} us")
    # 7. scatter: two shards gathered by an integer sum
    a = scr.local_topk(rows(0, 32), k20[:32])
    peer = H.Screen(W[S:].to(dev).contiguous(), offset=S)
    u = H.scatter(torch.stack([a, peer.local_topk(rows(0, 32), k20[:32])]), V)
    fl = torch.cat([H.full_head(rows(0, 32), w), H.full_head(rows(0, 32), peer.w)], 1)
    same = torch.equal(ref_topk(u, 20), ref_topk(fl, 20)) and torch.equal(u.float().argmax(1), fl.float().argmax(1))
    fin = (u != float("-inf"))
    same &= bool((u[fin] == fl[fin]).all()) and int(fin.sum()) == 32 * 40
    fails += not same
    print("  scatter of both shards:", "PASS" if same else "FAIL", flush=True)
    # 8. end to end through vLLM's own sampler steps: both shards, all M rows of a verify step, processed logits must be
    #    bitwise equal to the full head's (then every later step, greedy, Gumbel or rejection, is equal too)
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
    from vllm.v1.worker.gpu.sample.min_p import apply_min_p
    g = torch.Generator(device=dev).manual_seed(9)
    eos = torch.tensor([248046, 248044], device=dev)
    n = i = bad_id = bad_bits = bad_greedy = 0
    t0 = time.time()
    while n < ROWS:
        m = (8, 32, 6, 4, 24, 18, 32, 12, 3, 64)[i % 10]
        a = (n * (len(Hs) - 64) // ROWS)
        x = rows(a, a + m)
        pick = lambda *v: torch.tensor(v, device=dev)[torch.randint(0, len(v), (m,), device=dev, generator=g)]
        k, pp, tt, mp_ = pick(20, 20, 20, 1, 5, 10).int(), pick(.95, .95, .8, 1.), pick(1., 1., .3, .7), pick(0., 0., 0., .05)
        mask = i % 5 == 4  # a min_tokens rule masks the two stop ids: two more tokens per shard are kept
        keep = k + 2 * mask
        u = H.scatter(torch.stack([scr.local_topk(x, keep), peer.local_topk(x, keep)]), V)
        f = torch.cat([H.full_head(x, w), H.full_head(x, peer.w)], 1)
        idx, res = torch.arange(m, device=dev), []
        for lg in (u, f):
            lg = lg.float()
            if mask:
                lg[:, eos] = float("-inf")
            top = lg.max(1)
            arg = (lg == top.values[:, None]).int().argmax(1)  # lowest id among the maxima
            apply_temperature(lg, idx, tt)
            apply_min_p(lg, idx, mp_)
            res.append((apply_top_k_top_p(lg, k, pp), arg))
        (pu, au), (pf, af) = res
        bad_greedy += int((au != af).sum())
        bad_id += int(((pu > float("-inf")) != (pf > float("-inf"))).any(1).sum())
        bad_bits += int((pu != pf).any(1).sum())
        n += m; i += 1
    fails += bad_id + bad_bits + bad_greedy
    print(f"  sampler steps on {n} real rows in {i} calls: {bad_greedy} greedy tokens, {bad_id} kept sets, {bad_bits} processed rows differ ({time.time()-t0:.0f} s)", flush=True)
    del scr, peer
print("ALL", "PASS" if not fails else f"FAIL {fails}")
