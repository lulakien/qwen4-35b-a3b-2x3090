#!/usr/bin/env python3
"""Per-step view of a decode trace: GPU busy vs idle per step, and the biggest idle gaps with the kernels around them.

Steps are split at the target lm_head-sized gaps: any GPU idle gap >= --split-us starts a new step (between steps
the host runs the scheduler/sampler). Prints per-step span/busy/idle percentiles and the top recurring gap
positions (kernel before -> kernel after) so host-side stalls inside a step stand out.

usage: step_gaps.py TRACE.json.gz [--split-us 150] [--gap-us 8] [--skip 3]
"""
import argparse
import collections
import gzip
import json
import re
import statistics


def short(n, k=60):
    n = re.sub(r"<.*>", "<>", n)
    n = re.sub(r"\(.*", "", n)
    return n if len(n) <= k else n[: k - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--split-us", type=float, default=150.0)
    ap.add_argument("--gap-us", type=float, default=8.0)
    ap.add_argument("--skip", type=int, default=3, help="skip the first N steps (prefill, warmup)")
    a = ap.parse_args()
    with gzip.open(a.trace, "rt") as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    g = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
               key=lambda e: e["ts"])
    # merge into a busy timeline (union over streams), remembering the kernel that ends each busy run
    runs = []  # (start, end, first_name, last_name)
    for e in g:
        s, t = e["ts"], e["ts"] + e["dur"]
        if runs and s <= runs[-1][1]:
            r = runs[-1]
            if t > r[1]:
                runs[-1] = (r[0], t, r[2], e["name"])
        else:
            runs.append((s, t, e["name"], e["name"]))
    steps, cur = [], [runs[0]]
    for r in runs[1:]:
        if r[0] - cur[-1][1] >= a.split_us:
            steps.append(cur)
            cur = [r]
        else:
            cur.append(r)
    steps.append(cur)
    steps = steps[a.skip:-1] if len(steps) > a.skip + 1 else steps
    spans, busy, inner_idle, between = [], [], [], []
    gaps = collections.Counter()
    gap_t = collections.Counter()
    for i, st in enumerate(steps):
        sp = st[-1][1] - st[0][0]
        b = sum(r[1] - r[0] for r in st)
        spans.append(sp)
        busy.append(b)
        inner_idle.append(sp - b)
        for x, y in zip(st, st[1:]):
            gap = y[0] - x[1]
            if gap >= a.gap_us:
                k = f"{short(x[3])} -> {short(y[2])}"
                gaps[k] += 1
                gap_t[k] += gap
        if i + 1 < len(steps):
            between.append(steps[i + 1][0][0] - st[-1][1])
    q = lambda v: f"p50 {statistics.median(v)/1e3:.3f}  mean {statistics.mean(v)/1e3:.3f}"
    print(f"steps {len(steps)}")
    print(f"step GPU span (ms)        {q(spans)}")
    print(f"step GPU busy (ms)        {q(busy)}")
    print(f"idle inside step (ms)     {q(inner_idle)}")
    if between:
        print(f"idle between steps (ms)   {q(between)}")
        cyc = [s + b for s, b in zip(spans, between)]
        print(f"step cycle (ms)           {q(cyc)}")
    print(f"\nrecurring idle gaps >= {a.gap_us} us inside steps (per step avg us, count/step):")
    n = len(steps)
    for k, t in gap_t.most_common(25):
        print(f"  {t/n:8.1f} us  {gaps[k]/n:5.2f}x  {k}")


if __name__ == "__main__":
    main()
