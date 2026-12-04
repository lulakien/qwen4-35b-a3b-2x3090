import sys, torch, re
sys.path.insert(0, "/k")
import common_qsamr as C
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q
t = C.build(1024, 16384)
for s in sys.argv[1].split(","):
    cfg = s
    try:
        C.run_mr(t, cfg); torch.cuda.synchronize()
    except Exception as ex:
        print("FAIL", cfg, str(ex)[:120], flush=True)
for dc in Q._qsamr_attention_kernel.device_caches.values():
    for key, ck in dc[0].items():
        md = ck.metadata; ptx = ck.asm.get("ptx", "")
        waits = re.findall(r"cp\.async\.wait_group\s+(\d+)", ptx)
        name = f"w{md.num_warps}s{md.num_stages}_{md.shared}"
        open(f"/k/dev/{name}.ptx", "w").write(ptx)
        open(f"/k/dev/{name}.ttgir", "w").write(ck.asm.get("ttgir", ""))
        print(name, "regs", ck.n_regs, "spills", ck.n_spills, "smem", md.shared, "cp.async", ptx.count("cp.async.cg")+ptx.count("cp.async.ca"), "waits", waits, "bar.sync", ptx.count("bar.sync"), flush=True)
