"""Sweep hcfuse launch configs on this GPU: per cfg = (BN, BK, SPLIT, BH, num_warps, num_stages, MODE), the
CUDA-graph time per call with random int8 weights rotating through 8 copies (35 MB, > L2), registers and shared
memory; each result is checked bit-identical to the two-launch MODE 1 (same math). Pick the best into hcfuse.CFG
by hand (one config for all M keeps rows batch-invariant).

usage (inside the vLLM image, /skinny86 mounted): python3 tune_hcfuse.py ["cfg;cfg;..."] [ms, default 1,3,8,16]
"""
import itertools
import sys

import torch

from hcfuse_bench import HC, NI, F, graph_time, random_weights, unfused_mix

C = 8


def default_grid():
    return [(bn, bk, sp, bh, nw, ns, 0) for bn, bk, sp, bh, nw, ns in
            itertools.product((16, 32), (64, 128), (8, 16, 32), (16, 32), (4,), (3, 4)) if 8192 // sp >= bk]


def main():
    ws = random_weights(C)
    cfgs = ([tuple(map(int, c.split(","))) for c in sys.argv[1].split(";")] if len(sys.argv) > 1 and sys.argv[1]
            else default_grid())
    ms = [int(m) for m in (sys.argv[2] if len(sys.argv) > 2 else "1,3,8,16").split(",")]
    xs = {m: torch.randn(m, HC * 2048, device="cuda").bfloat16() for m in ms}
    print("unfused w8dense chain (4 kernels):",
          " ".join(f"M{m}={graph_time(lambda j: unfused_mix(xs[m], *ws[j % C][:4], NI), 64):.2f}" for m in ms),
          flush=True)
    for cfg in cfgs:
        line, res = [], ""
        for m in ms:
            if not F.supported(xs[m], ws[0][0], ws[0][2], HC, 256, NI, cfg):
                line.append(f"M{m}=unsupported")
                continue
            ro, ri = F.hc_mix(xs[m], *ws[0][:4], HC, 256, NI, cfg=cfg, mode=1)
            o, i = F.hc_mix(xs[m], *ws[0][:4], HC, 256, NI, cfg=cfg)
            assert torch.equal(o, ro) and torch.equal(i, ri), (cfg, m)
            res = "; ".join(f"regs={k.n_regs} spill={k.n_spills} smem={k.metadata.shared}" for k in F.LAST)
            t = graph_time(lambda j: F.hc_mix(xs[m], *ws[j % C][:4], HC, 256, NI, cfg=cfg), 64)
            line.append(f"M{m}={t:.2f}")
        print(cfg, " ".join(line), "|", res, flush=True)


if __name__ == "__main__":
    sys.exit(main())
