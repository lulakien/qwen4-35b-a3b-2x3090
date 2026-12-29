"""moe_sum + shared add (stock, two launches) vs moefast's fused kernel: bitwise equality and graph time.
usage: like test_moefast.py, one GPU: python3 /k/test_sumadd.py"""
import sys
import torch
sys.path.insert(0, "/k")
import moefast as MF
import vllm._custom_ops as ops

ok, K = True, 2048
g = torch.Generator("cuda").manual_seed(0)
for M in (1, 2, 3, 4, 7, 8, 12, 16, 24, 32):
    for scale in (1e-3, 1.0, 300.0):
        for _ in range(20):
            rows = (torch.randn(M, 8, K, device="cuda", generator=g) * scale * torch.rand(M, 8, 1, device="cuda", generator=g)).bfloat16()
            sh = (torch.randn(M, K, device="cuda", generator=g) * scale).bfloat16()
            o = torch.empty_like(sh); ops.moe_sum(rows, o)
            ok &= torch.equal((sh + o).view(torch.int16), MF.moe_sum_add(rows, sh).view(torch.int16))
print("bitwise equal:", ok, flush=True)


def gt(fn, reps=40):
    fn(0); torch.cuda.synchronize(); gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for i in range(reps): fn(i)
    best = 1e9
    for _ in range(30):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); gr.replay(); b.record(); torch.cuda.synchronize(); best = min(best, a.elapsed_time(b) * 1e3 / reps)
    return best


for M in (3, 4, 8, 32):
    rows = [torch.randn(M, 8, K, device="cuda", dtype=torch.bfloat16) for _ in range(8)]; sh = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    def stock(i):
        o = torch.empty_like(sh); ops.moe_sum(rows[i % 8], o); return sh + o
    print(f"M={M}: stock {gt(stock):.2f} us, fused {gt(lambda i: MF.moe_sum_add(rows[i % 8], sh)):.2f} us", flush=True)
sys.exit(not ok)
