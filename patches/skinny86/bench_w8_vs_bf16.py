import sys, torch; sys.path.insert(0,'/k'); import skinny86 as S, w8_gemm as W
def t(fn, reps=40):
    s=torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(0)
    torch.cuda.current_stream().wait_stream(s); g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps): fn(i)
    g.replay(); torch.cuda.synchronize(); a,b=torch.cuda.Event(True),torch.cuda.Event(True); a.record(); g.replay(); b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)*1e3/reps
tot_b=tot_w=0
for (n,k,cnt) in [(6144,2048,30),(32,2048,30),(2048,2048,40),(5248,2048,10),(272,8192,80),(8192,256,80),(512,2048,40),(2048,256,40),(1024,2048,2)]:
    C=8; ws=[torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.02 for _ in range(C)]; qs=[W.quantize(w) for w in ws]
    x=torch.randn(3,k,device='cuda',dtype=torch.bfloat16)
    cfg=S.plan_for(n,k,3)
    tb=t(lambda i: S.skinny_gemm(x,ws[i%C],cfg) if cfg else torch.nn.functional.linear(x,ws[i%C]))
    tw=t(lambda i: W.w8_gemm(x,*qs[i%C]))
    ref=x.float()@ws[0].float().t(); e=(W.w8_gemm(x,*qs[0]).float()-ref).abs().max().item()/ref.abs().max().item()
    tot_b+=tb*cnt; tot_w+=tw*cnt
    print(f"{n}x{k}: bf16 {tb:6.1f}us  w8 {tw:6.1f}us  x{tb/tw:.2f}  relerr {e:.4f}")
print(f"per target forward: bf16 {tot_b:.0f}us  w8 {tot_w:.0f}us")
