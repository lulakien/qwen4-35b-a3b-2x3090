#!/usr/bin/env python3
"""Compare two `test_ops.py --dump` directories, op by op.

  python3 compare_dumps.py DIR_A DIR_B

Reports, per op: whether the reference outputs are bitwise identical and the
max |delta|. Used to A/B two processes (autotune re-selection, cuBLAS
workspace settings, patched kernels).
"""

import sys

import torch


def main(a_dir, b_dir):
    import glob
    import os

    files = sorted(glob.glob(os.path.join(a_dir, "*.pt")))
    bad = 0
    for fa in files:
        name = os.path.basename(fa)
        fb = os.path.join(b_dir, name)
        if not os.path.exists(fb):
            print(f"{name}: MISSING in {b_dir}")
            continue
        ta = torch.load(fa, weights_only=False)
        tb = torch.load(fb, weights_only=False)
        if not isinstance(ta, (tuple, list)):
            ta, tb = (ta,), (tb,)
        eq, md, nd = True, 0.0, 0
        for x, y in zip(ta, tb):
            if not torch.equal(x, y):
                eq = False
            if x.dtype.is_floating_point:
                md = max(md, (x.float() - y.float()).abs().max().item())
                nd += int((x != y).sum())
        if not eq:
            bad += 1
        print(f"{name}: equal={eq} maxdiff={md:.3e} ndiff={nd}")
    print(f"# {bad}/{len(files)} ops differ")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
