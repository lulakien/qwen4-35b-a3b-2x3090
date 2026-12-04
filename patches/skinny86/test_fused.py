"""skinny86: fused split-K (last-CTA reduction) must be bit-identical to the two-kernel reduction, across shapes,
token counts, repeated calls (counter reset), concurrent streams, and CUDA-graph replay; plus timing of both."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skinny86 as S  # noqa: E402


def main():
    torch.manual_seed(0)
    plans = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans_sm86.json")))
    ok = True
    for key, per_m in plans.items():
        n, k = map(int, key.split("x"))
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        for m_s, cfg in per_m.items():
            if not cfg:
                continue
            for m in sorted({int(m_s), max(1, int(m_s) - 1)}):
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                ref = S.skinny_gemm(x, w, tuple(cfg), fused=False)
                same = all(torch.equal(S.skinny_gemm(x, w, tuple(cfg), fused=True), ref) for _ in range(20))
                ok &= same
                if not same:
                    print("MISMATCH", key, m, cfg)
    # concurrent streams, same shape, different inputs
    n, k = 2048, 2048
    cfg = (16, 128, 4, 2, 3)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    xs = [torch.randn(4, k, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    refs = [S.skinny_gemm(x, w, cfg, fused=False) for x in xs]
    streams = [torch.cuda.Stream() for _ in xs]
    torch.cuda.synchronize()
    outs = [None] * len(xs)
    for _ in range(50):
        for i, (s, x) in enumerate(zip(streams, xs)):
            with torch.cuda.stream(s):
                outs[i] = S.skinny_gemm(x, w, cfg)
        torch.cuda.synchronize()
        ok &= all(torch.equal(o, r) for o, r in zip(outs, refs))
    # graph capture + replay; timing fused vs unfused over a chain of decode-like GEMMs
    shapes = [(6144, 2048), (32, 2048), (2048, 2048), (272, 8192), (8192, 256), (512, 2048), (2048, 256)]
    ws = {sh: torch.randn(*sh, device="cuda", dtype=torch.bfloat16) * 0.02 for sh in shapes}
    m = 3
    xs = {sh: torch.randn(m, sh[1], device="cuda", dtype=torch.bfloat16) for sh in shapes}
    res = {}
    for fused in (False, True):
        def chain():
            return [S.skinny_gemm(xs[sh], ws[sh], S.plan_for(sh[0], sh[1], m) or (16, 128, 1, 2, 3), fused=fused)
                    for sh in shapes for _ in range(10)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            chain()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = chain()
        g.replay(); torch.cuda.synchronize()
        eager = chain()
        ok &= all(torch.equal(a, b) for a, b in zip(outs, eager))
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(50):
            g.replay()
        b.record(); torch.cuda.synchronize()
        res[fused] = a.elapsed_time(b) * 1e3 / 50
    print(f"graph chain of {len(shapes) * 10} GEMMs at M={m}: unfused {res[False]:.1f} us, fused {res[True]:.1f} us "
          f"({res[False] / res[True]:.3f}x)")
    print("ALL BIT-EXACT" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
