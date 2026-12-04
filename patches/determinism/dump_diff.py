#!/usr/bin/env python3
"""Locate the first divergent tensor between two detdump steps.

  python3 dump_diff.py <dumpdir> [stepA stepB]

Dumps are written per rank as r0/stepN/L{ll}_{tag}.pt where tag is one of
in, ple, attn, moe_in, moe_out, out.  The decoder layer runs in the order
  in -> [ple] -> [attn] -> [moe_in -> moe_out] -> out
so the first tag that differs localises the nondeterministic component.
"""

import json
import os
import sys

import torch

ORD = ["in", "ple", "attn", "moe_in", "moe_out", "out"]


def _one(d):
    vals = list(d.values())
    return vals[0]


def _pick(dumpdir):
    root = os.path.join(dumpdir, "r0")
    by_t = {}
    for s in sorted(os.listdir(root), key=lambda x: int(x[4:])):
        f = os.path.join(root, s, "L00_in.pt")
        if os.path.exists(f):
            t = int(_one(torch.load(f, weights_only=False)).shape[0])
            by_t.setdefault(t, []).append(s)
    for t, ss in sorted(by_t.items()):
        if len(ss) >= 2:
            print(json.dumps({"ntok": t, "all_steps": ss}), flush=True)
            return ss[0], ss[1]
    raise SystemExit("no two steps with the same token count: %r" %
                     {t: len(v) for t, v in by_t.items()})


def main(dumpdir, sa=None, sb=None):
    if sa is None:
        sa, sb = _pick(dumpdir)
    da = os.path.join(dumpdir, "r0", sa)
    db = os.path.join(dumpdir, "r0", sb)
    have = set(os.listdir(da)) & set(os.listdir(db))
    order = []
    for layer in range(64):
        for tag in ORD:
            f = "L%02d_%s.pt" % (layer, tag)
            if f in have:
                order.append((layer, tag, f))
    print(json.dumps({"a": sa, "b": sb, "compared": len(order)}), flush=True)

    first = None
    per_layer = {}
    for layer, tag, f in order:
        a = _one(torch.load(os.path.join(da, f), weights_only=False))
        b = _one(torch.load(os.path.join(db, f), weights_only=False))
        if a.shape != b.shape:
            print(json.dumps({"op": "L%d_%s" % (layer, tag),
                              "shape_mismatch": [list(a.shape), list(b.shape)]}))
            break
        eq = torch.equal(a, b)
        nd = int((a != b).sum())
        md = ((a - b).abs().max().item()) if a.numel() else 0.0
        per_layer.setdefault(layer, []).append((tag, eq, md, nd))
        if not eq and first is None:
            first = (layer, tag, md, nd)
            print(json.dumps({"first_divergence": "L%d_%s" % (layer, tag),
                              "maxdiff": float(md), "ndiff": nd,
                              "numel": int(a.numel())}), flush=True)

    for layer in sorted(per_layer):
        bad = [x for x in per_layer[layer] if not x[1]]
        print(json.dumps({"layer": layer,
                          "differs": [{"tag": t, "maxdiff": float(m),
                                       "nd": n} for t, _, m, n in bad]}))
    if first is None:
        print(json.dumps({"result": "bitwise identical in every dumped tensor"}))


if __name__ == "__main__":
    main(*sys.argv[1:])
