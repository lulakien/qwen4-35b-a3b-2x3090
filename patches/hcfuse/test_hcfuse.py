"""hcfuse test on one GPU, real Qwen4-35B-A3B HC weights quantized exactly as w8dense does (w8_gemm.quantize).

  (a) accuracy, M = 1..16: fused and the unfused w8dense chain (skinny86 GEMVs + stock hc_silu / hc_gate_mix) vs
      an fp64 reference from the same int8 weights; fused must be no worse than unfused
  (b) determinism: 20 repeated calls, concurrent streams and CUDA-graph replays bit-identical
  (c) the patched GatedResidual (hyperconnection.py mounted over the image file): mix() / combine_and_mix() with
      QWEN4_HCFUSE take the fused path and match the stock path; M > 16 and bf16 weights fall back
  (d) timing per mix in CUDA graphs, rotating 8 modules' weights (35 MB, > 6 MB L2), fused vs unfused

run: flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=1"' -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/tc \
       -v ~/.cache/skinny86-triton:/tc -v $PWD/patches/hcfuse:/k -v $PWD/patches/skinny86:/skinny86:ro \
       -v $PWD/patches/hcfuse/hyperconnection.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py:ro \
       -v /home/eren/ai/models/qwen4-35b-a3b-w4a16-fp8ple:/m:ro -e QWEN4_HCFUSE=1 -e QWEN4_HCFUSE_DIR=/k \
       --entrypoint python3 $IMAGE /k/test_hcfuse.py
"""
import json
import os
import sys

import torch
from safetensors import safe_open

from hcfuse_bench import EPS, HC, NI, R, F, W8, graph_time, grouped_gemma_rmsnorm, ref_mix, unfused_mix, w8_linear

MODEL = os.environ.get("HCFUSE_MODEL", "/m")
LAYERS = (0, 13, 26, 39)
ok = True


def check(cond, msg):
    global ok
    if not cond:
        ok = False
        print("FAIL:", msg, flush=True)


def load_modules():
    """{name: dict(norm, wd (bf16 [272|256, 8192]), wu (bf16), n_inj)} for 8 decoder HC modules + 2 final mixers."""
    wmap = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    prefixes = [f"model.language_model.layers.{i}.{k}_hyper_connection." for i in LAYERS for k in ("attn", "mlp")]
    prefixes += ["model.language_model.hyper_connection_mixer.", "mtp.hyper_connection_mixer."]

    def get(name):
        with safe_open(os.path.join(MODEL, wmap[name]), framework="pt", device="cpu") as f:
            return f.get_tensor(name).to("cuda", torch.bfloat16)

    mods = {}
    for p in prefixes:
        combine = (p + "block_inject_weight.weight") in wmap
        down = get(p + "input_mix_weight_down.weight")
        if combine:
            inj = get(p + "block_inject_weight.weight")
            pad = (-(R + NI)) % 16
            down = torch.cat([down, inj, down.new_zeros(pad, down.shape[1])])  # MergedColumnParallelLinear layout
        mods[p.rstrip(".")] = dict(norm=get(p + "hc_norm.weight"), wd=down.contiguous(),
                                   wu=get(p + "input_mix_weight_up.weight").contiguous(), n_inj=NI if combine else 0)
    for m in mods.values():
        m["qd"], m["sd"] = W8.quantize(m["wd"])
        m["qu"], m["su"] = W8.quantize(m["wu"])
    return mods


def hidden(m, seed):
    """Multi-stream residual-like input: N(0,1) with a few large outlier channels."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(m, HC * 2048, device="cuda", generator=g)
    idx = torch.randint(0, HC * 2048, (64,), device="cuda", generator=g)
    h[:, idx] *= 30
    return h.bfloat16()


def errs(y, ref):
    d = (y.double() - ref).abs()
    return d.max().item(), (d.square().mean().sqrt() / ref.square().mean().sqrt()).item()


def test_accuracy(mods):
    print("== (a) accuracy vs fp64 reference (same int8 weights), all modules, per M", flush=True)
    print("M | out max|err| fused / unfused | out rel-RMS fused / unfused | inj max|err| fused / unfused | "
          "out bitwise-equal fused==unfused", flush=True)
    for m in range(1, 17):
        acc = dict(fo=0.0, uo=0.0, fr=0.0, ur=0.0, fi=0.0, ui=0.0, eq=0, n=0)
        for j, (name, w) in enumerate(mods.items()):
            xn = grouped_gemma_rmsnorm(hidden(m, 1000 * m + j), w["norm"], EPS, HC)
            args = (xn, w["qd"], w["sd"], w["qu"], w["su"])
            fo, fi = F.hc_mix(*args, HC, R, w["n_inj"])
            uo, ui = unfused_mix(*args, w["n_inj"])
            ro, ri = ref_mix(*args, w["n_inj"])
            a, b = errs(fo, ro), errs(uo, ro)
            acc["fo"] = max(acc["fo"], a[0]); acc["uo"] = max(acc["uo"], b[0])
            acc["fr"] += a[1]; acc["ur"] += b[1]
            if w["n_inj"]:
                acc["fi"] = max(acc["fi"], errs(fi, ri)[0]); acc["ui"] = max(acc["ui"], errs(ui, ri)[0])
                check(fi.shape == ui.shape and fi.is_contiguous(), "injection shape/layout")
            else:
                check(fi is None and ui is None, "no-combine module returns no injection")
            acc["eq"] += (fo == uo).sum().item(); acc["n"] += fo.numel()
        k = len(mods)
        print(f"{m:2d} | {acc['fo']:.3e} / {acc['uo']:.3e} | {acc['fr'] / k:.3e} / {acc['ur'] / k:.3e} | "
              f"{acc['fi']:.3e} / {acc['ui']:.3e} | {acc['eq'] / acc['n']:.4f}", flush=True)
        # no worse than unfused: mean relative RMS within 2%, worst element within 1.5x (one bf16 ulp flip)
        check(acc["fr"] <= acc["ur"] * 1.02, f"M={m}: fused rel-RMS error above unfused")
        check(acc["fo"] <= acc["uo"] * 1.5 + 1e-6, f"M={m}: fused max error above unfused")
        check(acc["fi"] <= acc["ui"] * 1.5 + 1e-6, f"M={m}: fused injection error above unfused")


def test_determinism(mods):
    print("== (b) determinism", flush=True)
    names = list(mods)
    for m in (1, 3, 8, 16):
        w = mods[names[1]]
        xn = grouped_gemma_rmsnorm(hidden(m, 7 + m), w["norm"], EPS, HC)
        args = (xn, w["qd"], w["sd"], w["qu"], w["su"], HC, R, w["n_inj"])
        o0, i0 = F.hc_mix(*args)
        rep = all(torch.equal(o0, o) and torch.equal(i0, i) for o, i in (F.hc_mix(*args) for _ in range(20)))
        check(rep, f"M={m}: repeated calls differ")
        # concurrent streams, each its own module/input (per-stream counters)
        streams = [torch.cuda.Stream() for _ in range(3)]
        ins = []
        for s_i in range(3):
            ww = mods[names[s_i]]
            x = grouped_gemma_rmsnorm(hidden(m, 99 + s_i), ww["norm"], EPS, HC)
            ins.append((x, ww["qd"], ww["sd"], ww["qu"], ww["su"], HC, R, ww["n_inj"]))
        refs = [F.hc_mix(*a) for a in ins]
        torch.cuda.synchronize()
        conc = True
        for _ in range(20):
            outs = [None] * 3
            for s_i, s in enumerate(streams):
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    outs[s_i] = F.hc_mix(*ins[s_i])
            torch.cuda.synchronize()
            conc &= all(torch.equal(o[0], r[0]) and torch.equal(o[1], r[1]) for o, r in zip(outs, refs))
        check(conc, f"M={m}: concurrent streams differ")
        # CUDA graph: a chain of mixes over all modules (each feeds the next), replayed 20 times
        xs = [grouped_gemma_rmsnorm(hidden(m, 500 + j), mods[n]["norm"], EPS, HC) for j, n in enumerate(names)]

        def chain():
            outs, prev = [], None
            for j, n in enumerate(names):
                ww = mods[n]
                x = xs[j] if prev is None else xs[j] + prev.repeat(1, HC)  # data dependence between mixes
                o, i = F.hc_mix(x, ww["qd"], ww["sd"], ww["qu"], ww["su"], HC, R, ww["n_inj"])
                outs += [o] + ([i] if i is not None else [])
                prev = o
            return outs

        eager = chain()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            chain()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gouts = chain()
        same = True
        for _ in range(20):
            for t in gouts:
                t.fill_(0)
            g.replay()
            torch.cuda.synchronize()
            same &= all(torch.equal(a, b) for a, b in zip(gouts, eager))
        check(same, f"M={m}: graph replay differs from eager")
        print(f"M={m:2d}: 20 repeats identical={rep}  3 concurrent streams x20 identical={conc}  "
              f"graph chain of {len(names)} mixes x20 replays == eager: {same}", flush=True)


class _W8Apply:
    """= low_latency_gemm.Qwen4ExpW8LinearMethod.apply (w8dense)."""

    def apply(self, layer, x, bias=None):
        out = w8_linear(x, layer.weight, layer.w8_scale)
        return out if bias is None else out + bias


_DIST = []


def _init_dist():
    """Single-rank vLLM TP group (vLLM Linear layers read the TP rank even with disable_tp)."""
    if _DIST:
        return
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    cm = set_current_vllm_config(VllmConfig())  # kept entered for the rest of the test
    cm.__enter__()
    _DIST.append(cm)
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                 distributed_init_method=f"file:///tmp/hcfuse_dist_{os.getpid()}", backend="gloo")
    initialize_model_parallel(1, 1)


def build_gated_residual(HCM, w, w8=True):
    _init_dist()
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    cfg = HyperConnectionConfig(hc_count=HC, hidden_size=2048, params_dtype=torch.bfloat16, hc_lowrank=R,
                                rms_norm_eps=EPS, hc_per_branch_norm=True)
    with torch.device("cuda"):
        gr = HCM.GatedResidual(cfg, use_combine=w["n_inj"] > 0, prefix="t")
    gr.hc_norm.weight.data.copy_(w["norm"])
    down = gr.input_mix_weight_down_block_inject if w["n_inj"] else gr.input_mix_weight_down
    for lin, wb in ((down, w["wd"]), (gr.input_mix_weight_up, w["wu"])):
        if w8:
            q, s = W8.quantize(wb)
            lin.weight = torch.nn.Parameter(q, requires_grad=False)
            lin.w8_scale = torch.nn.Parameter(s, requires_grad=False)
            lin.quant_method = _W8Apply()
        else:
            lin.weight.data.copy_(wb)
    return gr


def test_module(mods):
    print("== (c) patched GatedResidual (fused vs stock path through mix / combine_and_mix)", flush=True)
    import vllm.models.qwen4_exp.nvidia.hyperconnection as HCM

    check(HCM._HCFUSE is not None, "QWEN4_HCFUSE=1 did not enable the fused path in hyperconnection.py")
    if HCM._HCFUSE is None:
        return
    fused_mod = HCM._HCFUSE
    calls = [0]
    real = fused_mod.hc_mix

    def counting(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    fused_mod.hc_mix = counting
    names = list(mods)
    for n in (names[0], names[3], names[-2]):
        w = mods[n]
        gr = build_gated_residual(HCM, w)
        for m in (1, 3, 16, 17):
            hs = hidden(m, 31 + m)
            blk = torch.randn(m, 2048, device="cuda").bfloat16()
            inj = torch.randn(m, HC, device="cuda").bfloat16()
            res = {}
            for path in ("fused", "stock"):
                HCM._HCFUSE = fused_mod if path == "fused" else None
                c0 = calls[0]
                r1 = gr.mix(hs)
                r2 = gr.combine_and_mix(hs, blk, inj)
                res[path] = (r1, r2, calls[0] - c0)
            HCM._HCFUSE = fused_mod
            exp_calls = 2 if m <= 16 else 0
            check(res["fused"][2] == exp_calls, f"{n} M={m}: fused path taken {res['fused'][2]}x, want {exp_calls}")
            worst = 0.0
            for a, b in zip(res["fused"][:2], res["stock"][:2]):
                check(torch.equal(a[0], b[0]), f"{n} M={m}: hidden_states differ")
                check((a[2] is None) == (b[2] is None), f"{n} M={m}: injection presence differs")
                for t1, t2 in ((a[1], b[1]), (a[2], b[2])):
                    if t1 is None:
                        continue
                    check(t1.shape == t2.shape, f"{n} M={m}: shape {t1.shape} vs {t2.shape}")
                    rel = ((t1.float() - t2.float()).abs().max() / t2.float().abs().max().clamp_min(1e-6)).item()
                    worst = max(worst, rel)
            # fp32 summation-order noise only: a bf16 ulp or two relative to the tensor's scale
            check(worst < 2e-2, f"{n} M={m}: fused vs stock max diff {worst:.3e} of max |value|")
            print(f"{n} M={m:2d}: fused calls {res['fused'][2]}, max |fused - stock| / max|stock| = {worst:.2e}",
                  flush=True)
    # bf16 weights (no w8dense) fall back to the stock path
    gr = build_gated_residual(HCM, mods[names[0]], w8=False)
    c0 = calls[0]
    gr.mix(hidden(3, 5))
    check(calls[0] == c0, "bf16 weights must take the stock path")
    print("bf16-weight module: fused calls", calls[0] - c0, "(stock path)", flush=True)
    fused_mod.hc_mix = real


def test_timing(mods):
    print("== (d) timing, us per mix (CUDA graph, rotating the 8 decoder modules' weights = 35 MB)", flush=True)
    names = [n for n in mods if mods[n]["n_inj"]]
    C = len(names)
    import vllm.models.qwen4_exp.nvidia.hyperconnection as HCM
    fused_mod = HCM._HCFUSE
    grs = [build_gated_residual(HCM, mods[n]) for n in names]
    rows = []
    for m in (1, 2, 3, 4, 8, 12, 16):
        hs = [hidden(m, 300 + j) for j in range(C)]
        xns = [grouped_gemma_rmsnorm(hs[j], mods[n]["norm"], EPS, HC) for j, n in enumerate(names)]
        blk = torch.randn(m, 2048, device="cuda").bfloat16()
        inj = torch.randn(m, HC, device="cuda").bfloat16()

        def core_unf(i):
            w = mods[names[i % C]]
            return unfused_mix(xns[i % C], w["qd"], w["sd"], w["qu"], w["su"], NI)

        def core_fused(i, mode=None):
            w = mods[names[i % C]]
            return F.hc_mix(xns[i % C], w["qd"], w["sd"], w["qu"], w["su"], HC, R, NI, mode=mode)

        def module_call(i):
            return grs[i % C].combine_and_mix(hs[i % C], blk, inj)

        r = {"M": m}
        r["unfused 4 kernels"] = graph_time(core_unf, 64)
        r["fused"] = graph_time(core_fused, 64)
        r["fused 2-launch"] = graph_time(lambda i: core_fused(i, mode=1), 64)
        HCM._HCFUSE = None
        r["combine_and_mix stock"] = graph_time(module_call, 64)
        HCM._HCFUSE = fused_mod
        r["combine_and_mix fused"] = graph_time(module_call, 64)
        rows.append(r)
    keys = [k for k in rows[0] if k != "M"]
    print("| M | " + " | ".join(keys) + " | speedup (combine_and_mix) |")
    print("|---|" + "---|" * (len(keys) + 1))
    for r in rows:
        print(f"| {r['M']} | " + " | ".join(f"{r[k]:.2f}" for k in keys)
              + f" | {r['combine_and_mix stock'] / r['combine_and_mix fused']:.2f}x |", flush=True)


def main():
    torch.manual_seed(0)
    print("hcfuse cfg:", F.CFG, flush=True)
    mods = load_modules()
    print("modules:", ", ".join(f"{n} down{tuple(w['wd'].shape)}" for n, w in mods.items()), flush=True)
    test_accuracy(mods)
    test_determinism(mods)
    test_module(mods)
    test_timing(mods)
    print("ALL OK" if ok else "FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
