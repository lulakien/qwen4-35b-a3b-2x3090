"""One GPU, no model: exact-size pinned table vs torch's (RAM used, same bytes read by the GPU, lookup speed)."""
import os, time
import torch
from vllm.platforms import current_platform; current_platform.import_kernels()
from vllm.models.qwen4_exp.common import ngram_embedding as m
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as view

GIB, DIM = 2**30, 128
ROWS = int(float(os.environ.get("GIB", "9.5")) * GIB) // DIM

def avail():
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20

torch.cuda.current_stream()
ids = torch.randint(0, ROWS, (64, 16 * 512), device="cuda", generator=torch.Generator("cuda").manual_seed(0))
ids[0, 0], ids[0, 1] = 0, ROWS - 1
got = {}
for name, flag in (("torch", "0"), ("exact", "1")):
    os.environ["QWEN4_PLE_EXACT"] = flag
    a = avail()
    t = m._pinned_empty_exact(ROWS, DIM, torch.float8_e4m3fn)
    used = a - avail()
    assert t.is_pinned() and t.shape == (ROWS, DIM) and t.dtype == torch.float8_e4m3fn
    raw = t.view(torch.int64)
    step = 1 << 24
    for i in range(0, ROWS, step):
        n = min(step, ROWS - i)
        raw[i:i + n] = torch.arange(i, i + n).unsqueeze(1)
    g = view(t).view(torch.int64)
    got[name] = torch.stack([g[i].sum(-1) for i in ids]).cpu()
    assert (got[name] == ids.cpu() * 16).all(), "wrong rows"
    res = []
    for _ in range(5):
        torch.cuda.synchronize(); s = time.perf_counter()
        for i in ids: g[i]
        torch.cuda.synchronize(); res.append((time.perf_counter() - s) / len(ids) * 1e6)
    print(f"{name}: asked {ROWS * DIM / GIB:.2f} GiB, RAM used {used:.2f} GiB, lookup of 512 tokens {min(res):.0f} us (runs {[round(x) for x in res]})", flush=True)
    del g, raw, t
    if flag == "0": torch._C._host_emptyCache()
assert torch.equal(got["torch"], got["exact"]); print("PASS same rows")
