import importlib.util, sys, torch, time
spec = importlib.util.spec_from_file_location("qi", "/det/qsa_indexer.py"); qi = importlib.util.module_from_spec(spec); spec.loader.exec_module(qi)
ok = True
for rows, n in [(1,512),(3,512),(8,512),(24,512),(7616,512),(5,300),(64,2051),(2,4096)]:
    for kind in ("rand","pad"):
        x = torch.randint(-1, 200000, (rows, n), dtype=torch.int32, device="cuda")
        if kind=="pad": x[:, n//2:] = -1
        ref = x.sort(dim=-1, descending=True).values
        y = x.clone(); qi._sort_rows_desc(y); torch.cuda.synchronize()
        e = torch.equal(y, ref); ok &= e
        print(rows, n, kind, "equal" if e else "MISMATCH")
def bench(f, x, it=200):
    for _ in range(10): f(x)
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        f(x)
        with torch.cuda.graph(g): 
            for _ in range(10): f(x)
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(it): g.replay()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/it/10*1e6
for rows in (3, 8, 7616):
    x = torch.randint(-1, 200000, (rows, 512), dtype=torch.int32, device="cuda")
    a = bench(lambda t: t.copy_(t.sort(dim=-1, descending=True).values), x)
    b = bench(qi._sort_rows_desc, x)
    print(f"rows={rows}: torch.sort+copy {a:.1f} us, triton {b:.1f} us")
print("ALL_OK" if ok else "FAIL")
