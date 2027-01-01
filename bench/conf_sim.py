#!/usr/bin/env python3
"""Draft-length policies on recorded drafts (scripts/job_rec.sh: the drafter's 7 drafts and 16 selector scores at EVERY output position).
Every policy walks the recorded text with its own step starts, so a shorter step really starts the next one earlier.
Sessions are split in two halves; whatever is fitted (acceptance model, thresholds) comes from the other half.
usage: conf_sim.py RECDIR turns.json,turns2.json [base_ms(k=0) per_token_ms]   cost of a step: base + per * k"""
import glob, json, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = 7


def load(rec, turns_files):
    turns = [t for f in turns_files.split(",") for t in json.load(open(f))["turns"]]
    key = lambda plen, out: (len(out), plen, tuple(out[:64]))
    by = {}
    for t in turns:
        by.setdefault(key(len(t["prompt_ids"]), t["output_ids"]), t)
    ser = json.load(open(os.path.join(rec, "serials.json")))
    z = [np.load(f) for f in sorted(glob.glob(os.path.join(rec, "rec_*.npz")))]
    S, P, D, C = (np.concatenate([x[k] for x in z]) for k in ("serial", "pos", "draft", "scores"))
    out = []
    for s in np.unique(S):
        if s < 0: continue
        n, plen, *head = ser[s]
        t = by.get((n, plen, tuple(head)))
        if t is None: continue
        o = np.array(t["output_ids"])
        i = np.where(S == s)[0]
        m = np.full(n + 1, -1); f = np.zeros((n + 1, K)); mg = np.zeros((n + 1, K))
        for a in i:
            p = P[a]
            if p < 1 or p >= n: continue
            tgt = o[p:p + K]
            eq = D[a][:len(tgt)] == tgt
            m[p] = len(tgt) if eq.all() else int(np.argmin(eq))
            sc = C[a].astype(np.float64)
            r = np.exp(sc[:, 1:] - sc[:, :1]).sum(1)
            f[p] = np.clip(-np.log(np.maximum(r, 1e-18)), -40, 40)
            mg[p] = np.minimum(sc[:, 0] - sc[:, 1], 40)
        ok = (m[1:n] >= 0).mean() if n > 1 else 0
        if n < 9 or ok < 0.98: 
            if n >= 9: print("skip serial", s, "coverage %.2f" % ok, n)
            continue
        cat = t["style"] if t["style"] in ("prose", "code") else "agent"
        out.append(dict(session=t["session"], cat=cat, n=n, m=np.maximum(m, 0), f=f, mg=mg, left=n - np.arange(n + 1), think=t.get("think", True)))
    return out


def design(R, key="f"):
    """rows (position j, feature) -> label, observed only while the prefix matched"""
    J, X, Y = [], [], []
    for r in R:
        p = np.arange(1, r["n"] - K)
        for j in range(K):
            s = r["m"][p] >= j
            J.append(np.full(s.sum(), j)); X.append(r[key][p[s], j]); Y.append(r["m"][p[s]] > j)
    return np.concatenate(J), np.concatenate(X), np.concatenate(Y).astype(float)


def fit(R, key="f"):
    """p_j = sigmoid(w f + b_j), Newton"""
    J, X, Y = design(R, key)
    A = np.zeros((len(X), K + 1)); A[:, 0] = X; A[np.arange(len(X)), 1 + J] = 1
    th = np.array([0.5] + [-0.2] * K)
    for _ in range(25):
        p = 1 / (1 + np.exp(-A @ th)); W = p * (1 - p)
        th += np.linalg.solve(A.T @ (A * W[:, None]) + 1e-3 * np.eye(K + 1), A.T @ (Y - p))
    p = np.clip(1 / (1 + np.exp(-A @ th)), 1e-9, 1 - 1e-9)
    return th, -(Y * np.log(p) + (1 - Y) * np.log(1 - p)).mean()


def survival(r, th, key="f"):
    return np.cumprod(1 / (1 + np.exp(-(r[key] * th[0] + th[1:]))), axis=1)


def walk(r, choose, cost):
    """choose(p, hist) -> k. hist: list of (p, k, got) of earlier steps. returns tokens, ms, steps"""
    p, tok, ms, hist = 1, 0, 0.0, []
    while p < r["n"]:
        k = choose(p, hist)
        g = min(r["m"][p], k) + 1
        g = min(g, r["n"] - p)
        hist.append((p, k, g)); tok += g; ms += cost[k]; p += g
    return tok, ms, len(hist)


def total(R, mk, cost):
    a = np.array([walk(r, mk(r), cost) for r in R], dtype=float).sum(0)
    return a


WID = (7,)


def up(k, widths):
    return min(w for w in widths if w >= k)


def p_fixed(k): return lambda r: (lambda p, h: k)


def p_oracle(widths): return lambda r: (lambda p, h: up(min(r["m"][p], K), widths))


def p_recent(lo, thr, win, lag=2, init=4.5):
    def mk(r):
        st = [init, 0]
        def c(p, h):
            while st[1] < len(h) - lag:
                _, k, g = h[st[1]]
                got = g if g <= k or k == K else K + 1
                st[0] += (got - st[0]) / win; st[1] += 1
            return lo if st[0] < thr else K
        return c
    return mk


def stop_k(S, thr, widths):
    """largest allowed width: go past width w only if the survival of draft w+1 is above thr (a stopping rule: unbiased)"""
    k = widths[0]
    for a, b in zip(widths, widths[1:]):
        if S[a] >= thr: k = b
        else: break
    return k


def p_conf(SV, thr, widths):
    def mk(r):
        S = SV[id(r)]
        return lambda p, h: stop_k(S[p], thr, widths)
    return mk


def p_stale(SV, thr, widths, lag=1, mix=0.0):
    """survival curve of the step `lag` steps ago, conditioned on nothing newer"""
    def mk(r):
        S = SV[id(r)]
        return lambda p, h: stop_k(S[h[-lag][0]], thr, widths) if len(h) >= lag else K
    return mk


def main():
    rec, tf = sys.argv[1:3]
    base, per = (float(x) for x in (sys.argv[3:5] or ("5.96", "0.28")))
    cost = base + per * np.arange(K + 1)
    R = load(rec, tf)
    print(len(R), "turns", sum(r["n"] for r in R), "tokens; cost k=0..7", np.round(cost, 2))
    sess = sorted({r["session"].replace("_nothink", "") for r in R})
    half = {s: i % 2 for i, s in enumerate(sorted(sess, key=lambda s: hashlib.md5(s.encode()).hexdigest()))}
    F = [[r for r in R if half[r["session"].replace("_nothink", "")] == h] for h in (0, 1)]
    for key in ("f", "mg"):
        for h in (0, 1):
            th, ll = fit(F[1 - h], key)
            J, X, Y = design(F[h], key); p = np.clip(1 / (1 + np.exp(-(X * th[0] + th[1:][J]))), 1e-9, 1 - 1e-9)
            print(key, "fit on", 1 - h, np.round(th, 2), "loss in/out %.3f %.3f" % (ll, -(Y * np.log(p) + (1 - Y) * np.log(1 - p)).mean()),
                  "base-rate loss %.3f" % -(Y.mean() * np.log(Y.mean()) + (1 - Y.mean()) * np.log(1 - Y.mean())))
    SV = {}
    for h in (0, 1):
        th, _ = fit(F[1 - h])
        for r in F[h]: SV[id(r)] = survival(r, th)
    SVtr = {}
    for h in (0, 1):      # in-sample survival, only for tuning thresholds on the training half
        th, _ = fit(F[h])
        for r in F[h]: SVtr[id(r)] = survival(r, th)
    cats = ("agent", "code", "prose", "all")
    sel = lambda R, c: [r for r in R if c == "all" or r["cat"] == c]
    def report(name, cand):
        """cand: list of (label, fn(SV) -> policy); choose the best on the other half, apply to this one"""
        g = {}; picks = []
        for h in (0, 1):
            best = max(cand, key=lambda c: (lambda a: a[0] / a[1])(total(F[1 - h], c[1](SVtr), cost)))
            picks.append(best[0])
            for c in cats:
                g[c] = g.get(c, 0) + total(sel(F[h], c), best[1](SV), cost)
        b = {c: total(sel(R, c), p_fixed(K), cost) for c in cats}
        print(f"{name:34s}" + "  ".join(f"{c} {100 * (g[c][0] / g[c][1] / (b[c][0] / b[c][1]) - 1):+5.1f}% (al {g[c][0] / g[c][2]:.2f})" for c in cats), picks)
    print("base:", {c: "%.0f tok/s al %.2f" % (1e3 * a[0] / a[1], a[0] / a[2]) for c in cats for a in [total(sel(R, c), p_fixed(K), cost)]})
    T = (0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.27, 0.33, 0.4)
    full = tuple(range(0, K + 1)); sets = {"all": full, "1-7": full[1:], "3,5,7": (3, 5, 7), "2,4,7": (2, 4, 7), "3,7": (3, 7), "4,7": (4, 7), "2,3,5,7": (2, 3, 5, 7), "1,3,5,7": (1, 3, 5, 7), "1,2,4,7": (1, 2, 4, 7)}
    report("oracle", [("", lambda SV: p_oracle(full))])
    report("oracle 2,4,7", [("", lambda SV: p_oracle((2, 4, 7)))])
    report("best fixed k", [(k, lambda SV, k=k: p_fixed(k)) for k in range(2, 8)])
    report("recent acceptance (r6 dynk)", [((lo, t, w), lambda SV, lo=lo, t=t, w=w: p_recent(lo, t, w)) for lo in (3, 4, 5) for t in (2.75, 3.25, 4) for w in (4, 8)])
    for lag in (1, 2):
        report(f"confidence {lag} step(s) old", [(t, lambda SV, t=t, lag=lag: p_stale(SV, t, full[1:], lag)) for t in T])
    for n, w in sets.items():
        report(f"this step's confidence, widths {n}", [(t, lambda SV, t=t, w=w: p_conf(SV, t, w)) for t in T])


if __name__ == "__main__":
    main()
