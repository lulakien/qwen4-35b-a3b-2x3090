import sys, torch, statistics
sys.path.insert(0, "/k")
import common_qsamr as C
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q
from torch.profiler import profile, ProfilerActivity
for ctx in (16384, 65536):
    t = C.build(7616, ctx)
    for spec in sys.argv[1].split(","):
        for _ in range(3): C.run_mr(t, spec)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5): C.run_mr(t, spec)
            torch.cuda.synchronize()
        agg = {}
        for e in prof.events():
            if e.device_type.name == "CUDA":
                agg.setdefault(e.name[:40], []).append(e.device_time_total / 1000)
        print(ctx, spec, {k: (round(sum(v) / 5, 3), sorted(round(x, 3) for x in v)[:: max(1, len(v) // 4)]) for k, v in agg.items()}, flush=True)
