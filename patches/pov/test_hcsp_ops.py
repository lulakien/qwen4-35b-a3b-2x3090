"""[hcsp] hcsp_ops.py vs the stock path (add_ -> hc_combine_norm; up GEMM -> hc_gate_mix; one down GEMM), and timing.
  docker run --rm --gpus '"device=1"' -v ~/.cache/qwen4-w4a16:/root/.cache -e TRITON_CACHE_DIR=/root/.cache/triton \
    -v $PWD/patches/pov/hcsp_ops.py:$SITE/vllm/models/qwen4_exp/nvidia/ops/hcsp_ops.py:ro -v $PWD/patches/pov:/t:ro \
    --entrypoint python3 $IMAGE /t/test_hcsp_ops.py       (SITE=/usr/local/lib/python3.14/dist-packages)
"""
import statistics as st

import torch

from vllm.models.qwen4_exp.nvidia.ops import hc as H, hcsp_ops as S

D = torch.device("cuda")
bf = dict(device=D, dtype=torch.bfloat16)


def tm(f, n=15):
    f(); f(); r = []
    for _ in range(n):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize(); a.record(); f(); f(); b.record(); b.synchronize()
        r.append(a.elapsed_time(b) * 500)
    return st.median(r)


torch.manual_seed(0)
wu, wd = torch.randn(8192, 256, **bf) * .02, torch.randn(272, 8192, **bf) * .02
nw = torch.randn(8192, **bf) * .1
bad = 0
for M in (505, 1003, 1536, 1792, 1856, 1920, 2048, 2304):
    hs = torch.randn(M, 8192, **bf) * 3
    x = torch.randn(M + 7, 2048, **bf)
    a, b, down = x[7:], torch.randn(M, 2048, **bf), torch.randn(M, 272, **bf)
    inj = down[:, 256:260]
    r0 = H.hc_combine_norm(hs, a + b, inj, nw, 1e-6, 4)
    r1 = S.combine_norm_sum(hs, a, b, inj, nw, 1e-6, 4)
    lr = H.hc_silu(down[:, :256], 4)
    big = torch.zeros(M + 100, 2048, **bf)
    g0 = H.hc_gate_mix(r0[1], lr @ wu.t(), 4)
    S.up_gate_mix(lr, r0[1], wu, big[100:])
    d0, d1 = r0[1] @ wd.t(), S.mm_rows(r0[1], wd)
    ok = [torch.equal(r0[0], r1[0]), torch.equal(r0[1], r1[1]), torch.equal(g0, big[100:]), not big[:100].any().item()]
    bad += not all(ok)
    t0 = tm(lambda: H.hc_combine_norm(hs, a + b, inj, nw, 1e-6, 4))
    t1 = tm(lambda: S.combine_norm_sum(hs, a, b, inj, nw, 1e-6, 4))
    t2 = tm(lambda: H.hc_gate_mix(r0[1], lr @ wu.t(), 4))
    ts = {(m, n, w): round(tm(lambda: S.up_gate_mix(lr, r0[1], wu, big[100:], m, n, 32, w, s)), 1)
          for m, n, w, s in ((64, 128, 4, 4), (128, 128, 4, 3), (128, 128, 8, 4), (64, 128, 4, 2), (64, 256, 4, 3), (128, 256, 8, 3))}
    print(M, "equal (streams, normed, mix, bounds):", ok, f"down max diff {(d0.float() - d1.float()).abs().max():.2g}",
          f"| add+cnorm {t0:.0f} -> {t1:.0f} us | up+mix {t2:.0f} -> {ts} | down {tm(lambda: r0[1] @ wd.t()):.0f} -> "
          f"{tm(lambda: S.mm_rows(r0[1], wd)):.0f}", flush=True)
# moe_sum_shared: error vs fp64, against the unfused moe_sum -> gate -> add (three bf16 roundings)
import vllm._custom_ops as ops  # noqa: E402

for M in (1888, 3840):
    r, sh, g = torch.randn(M, 8, 2048, **bf) * .1, torch.randn(M, 2048, **bf) * .1, torch.randn(M, 1, **bf)
    ref = r.double().sum(1) + torch.sigmoid(g.double()) * sh.double()

    def unfused():
        o = torch.empty(M, 2048, **bf)
        ops.moe_sum(r, o)
        return o + sh * torch.sigmoid(g)

    o0, o1 = unfused(), S.moe_sum_shared(r, sh, g, torch.empty(M, 2048, **bf))
    e0, e1 = (o0.double() - ref).abs(), (o1.double() - ref).abs()
    bad += bool(e1.max() > e0.max() or e1.mean() > e0.mean())
    ts = {(b, w): round(tm(lambda: S.moe_sum_shared(r, sh, g, o1, b, w))) for b, w in ((256, 4), (512, 4), (1024, 4), (2048, 4), (2048, 8))}
    print(M, f"moe_sum+gate+add: max/mean err vs fp64 {e0.max():.2e}/{e0.mean():.2e} -> {e1.max():.2e}/{e1.mean():.2e}; "
          f"{tm(unfused):.0f} -> {ts} us", flush=True)
print("PASS" if not bad else "FAIL")
