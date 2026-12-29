"""in_proj_qkvz (6144x2048) + in_proj_ba (32x2048) int8 GEMVs: one 6176-row launch vs two (sequential, and ba on an
aux stream as today). us per layer over 30 distinct layers, CUDA graph."""
import itertools, json, sys, torch
sys.path.insert(0, "/s")
import skinny86 as S
dev = "cuda"; NL = 24
q = [torch.randint(-127, 128, (6176, 2048), dtype=torch.int8, device=dev) for _ in range(NL)]
s = [torch.rand(6176, device=dev) * 1e-3 for _ in range(NL)]
def t(fn, reps=60):
    g = torch.cuda.CUDAGraph(); fn(0); torch.cuda.synchronize(); keep = []
    with torch.cuda.graph(g):
        for l in range(NL): keep.append(fn(l))
    best = 1e9
    for _ in range(4):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); a.record()
        for _ in range(reps): g.replay()
        b.record(); torch.cuda.synchronize(); best = min(best, a.elapsed_time(b) * 1e3 / reps / NL)
    return round(best, 2)
aux = torch.cuda.Stream()
for M in (3, 8):
    x = torch.randn(M, 2048, device=dev).to(torch.bfloat16)
    ba_cfg = S.plan_for(32, 2048, M, S.PLANS_W8); qk = S.plan_for(6144, 2048, M, S.PLANS_W8)
    qkvz = lambda l, c=qk: S.skinny_gemm(x, q[l][:6144], c, scale=s[l][:6144])
    ba = lambda l: S.skinny_gemm(x, q[l][6144:], ba_cfg, scale=s[l][6144:])
    def par(l):
        cur = torch.cuda.current_stream()
        aux.wait_stream(cur)
        with torch.cuda.stream(aux): r = ba(l)
        r2 = qkvz(l); cur.wait_stream(aux); return r, r2
    with torch.cuda.stream(aux): ba(0)
    r = dict(M=M, qkvz=t(qkvz), ba=t(ba), seq=t(lambda l: (ba(l), qkvz(l))), par=t(par))
    ref = qkvz(0)
    for cfg in [(32,128,1,4,3),(32,128,1,4,2),(32,128,1,4,4),(32,256,1,4,2),(32,256,1,4,3),(32,64,1,4,3),(32,64,1,2,3),(32,128,1,2,3),(32,64,1,2,4),
                (16,128,1,2,3),(16,128,1,4,3),(16,256,1,2,2),(16,64,1,2,3),(64,128,1,4,3),(64,128,2,4,3),(64,64,1,4,3),(32,128,2,4,3),(32,128,2,2,3),(64,128,4,4,3),(64,64,2,4,3)]:
        f = lambda l: S.skinny_gemm(x, q[l], cfg, scale=s[l])
        r[str(cfg)] = (t(f), torch.equal(f(0)[:, :6144], ref))
    print(json.dumps(r, indent=0), flush=True)
