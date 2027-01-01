#!/usr/bin/env python3
"""Paired replay: decode tok/s of B against A on the same recorded turns, 95% bootstrap over sessions. usage: paired_ci.py A.json B.json"""
import json, sys
import numpy as np
A, B = ({(r["session"], r["turn"]): r for r in json.load(open(f))["rows"]} for f in sys.argv[1:3])
g = {}
for k, a in A.items():
    b = B[k]; assert a["out"] == b["out"]
    c = a["style"] if a["style"] in ("prose", "code") else "agent"
    g.setdefault(c, {}).setdefault(k[0], []).append((a["out"] - a["steps"][0][1], a["wall"] - a["ttft"], b["wall"] - b["ttft"], len(a["steps"]) - 1, len(b["steps"]) - 1))
g["all"] = {k: v for c in list(g.values()) for k, v in c.items()}
for c, s in g.items():
    x = np.array([np.sum(v, 0) for v in s.values()]); rng = np.random.default_rng(0)
    t = x.sum(0); bs = [(lambda y: y[1] / y[2] - 1)(x[rng.integers(0, len(x), len(x))].sum(0)) for _ in range(4000)]
    print(f"{c:6s} {len(x):3d} sessions {int(t[0]):6d} tokens  {t[0]/t[1]:6.1f} -> {t[0]/t[2]:6.1f} tok/s per stream  {100*(t[1]/t[2]-1):+5.1f}% [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]  accept_len {t[0]/t[3]:.2f} -> {t[0]/t[4]:.2f}")
