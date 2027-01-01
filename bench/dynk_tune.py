#!/usr/bin/env python3
"""Acceptance model and thresholds for `dynk` from the recording (job_rec.sh) and the measured step costs (step_cost.py).
Tunes on session half --tune, reports the simulated gain over fixed 7 on the other half. Prints the two env values.
usage: dynk_tune.py RECDIR TURNS cost.json --widths 2,3,5,7 [--all 2,3,4,5,6,7] [--tune 0] [--ctl FILE]
--all: the widths the server captured (thresholds of captured but unused widths are written as 0 = always go on)"""
import argparse, hashlib, json
import numpy as np
from conf_sim import K, fit, load, survival
ap = argparse.ArgumentParser(); ap.add_argument("rec"); ap.add_argument("turns"); ap.add_argument("cost"); ap.add_argument("--widths", default="2,3,5,7")
ap.add_argument("--all", default=""); ap.add_argument("--tune", default="0"); ap.add_argument("--ctl", default=""); ap.add_argument("--coef", default=""); ap.add_argument("--n", default="1,2,4")
a = ap.parse_args()
W = [int(x) for x in a.widths.split(",")]; ALL = [int(x) for x in (a.all or a.widths).split(",")]
raw = json.load(open(a.cost))
cost = {int(n): {int(m): float(np.mean(v)) for m, v in r.items() if m.isdigit()} for n, r in raw.items()}
R = load(a.rec, a.turns)
sess = sorted({r["session"].replace("_nothink", "") for r in R})
half = {s: i % 2 for i, s in enumerate(sorted(sess, key=lambda s: hashlib.md5(s.encode()).hexdigest()))}
side = lambda h: [r for r in R if half[r["session"].replace("_nothink", "")] == h]
TR = R if a.tune == "all" else side(int(a.tune)); TE = R if a.tune == "all" else side(1 - int(a.tune))
th = np.array([float(x) for x in a.coef.split(":")]) if a.coef else fit(TR)[0]


def sim(RR, n, c, thr, fixed=None):
    """(tokens per ms, accept_len) of n streams; stops when fewer than n are left"""
    SV = [survival(r, th)[:, [w for w in W[:-1]]].tolist() if fixed is None else None for r in RR]; M = [r["m"].tolist() for r in RR]; N = [r["n"] for r in RR]
    order = list(np.random.default_rng(0).permutation(len(RR))); act, tok, ms, st = [], 0, 0.0, 0
    while True:
        while len(act) < n and order: act.append([order.pop(), 1])
        if len(act) < n: break
        if fixed is None:
            k = W[0]
            for j in range(len(W) - 1):
                if sum(SV[i][p][j] for i, p in act) >= thr[j] * n: k = W[j + 1]
                else: break
        else: k = fixed
        ms += c[k]; st += 1
        for s in act:
            g = min(M[s[0]][s[1]], k) + 1; g = min(g, N[s[0]] - s[1]); tok += g; s[1] += g
        act = [s for s in act if s[1] < N[s[0]]]
    return tok / ms, tok / st / n


thr = {}
for n in (int(x) for x in a.n.split(",")):
    c = cost[n]; f = lambda t: sim(TR, n, c, t)[0]
    best = max(([t] * (len(W) - 1) for t in (0.08, 0.12, 0.16, 0.2, 0.25, 0.31, 0.38)), key=f); bv = f(best)
    for j in range(len(W) - 1):
        for m in (0.6, 0.8, 1.25, 1.6):
            t = list(best); t[j] = round(t[j] * m, 3); v = f(t)
            if v > bv: best, bv = t, v
    thr[n] = best
    b, g = sim(TE, n, c, None, K), sim(TE, n, c, best)
    print(f"n={n}: cost {c} thresholds {best}; held-out gain {100 * (g[0] / b[0] - 1):+.1f}% (accept_len {b[1]:.2f} -> {g[1]:.2f}); tuning half {100 * (bv / sim(TR, n, c, None, K)[0] - 1):+.1f}%", flush=True)
if 3 not in thr and 2 in thr and 4 in thr: thr[3] = [round((x + y) / 2, 3) for x, y in zip(thr[2], thr[4])]
full = lambda t: [dict(zip(W, t)).get(w, 0.0) for w in ALL[:-1]]
ts = "/".join(":".join(f"{x:g}" for x in full(thr[n])) for n in sorted(thr))
print("QWEN4_DYNK_COEF=" + ":".join(f"{x:.3f}" for x in th)); print("QWEN4_DYNK_THR=" + ts)
if a.ctl: open(a.ctl, "w").write("t " + ts)
