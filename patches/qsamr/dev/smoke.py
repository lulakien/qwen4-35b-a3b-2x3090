import sys, time, torch
sys.path.insert(0, "/k")
import common_qsamr as C
SPECS = ["8/64/4/1/4/0", "8/64/4/1/4/300", "8/64/4/1/4/1", "16/32/8/1/4/0", "4/32/4/2/2/150"]
for rows, ctx, reqs in [(512, 16384, 2), (64, 64, 1), (600, 600, 1), (256, 16384, 1), (300, 4096, 3), (1000, 3000, 7)]:
    t = C.build(rows, ctx, requests=reqs)
    ref = C.ref_fp64(t)
    C.run_stock(t); torch.cuda.synchronize(); s = C.err(t["out"], ref)
    line = f"{rows} {ctx} {reqs} stock max {s['max_abs']:.3e} rms {s['rms']:.3e} |"
    for sp in SPECS:
        t["out"].fill_(float("nan")); C.run_mr(t, sp); torch.cuda.synchronize(); m = C.err(t["out"], ref)
        line += f" R{sp.split("/")[0]} {m['max_abs']:.3e}/{m['rms']:.3e}"
    print(line, flush=True)
