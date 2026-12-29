#!/usr/bin/env python3
"""Per-decode-step time budget from a trace_events.py TSV: which kernels sit on the critical path.

Steps are cut at the target-logits copy-engine gather / largest regular marker (--mark, a regex on the kernel name
that occurs once per step). For every instant the step is charged to exactly one stream (the busiest one), so the
"critical" column sums to the step's wall time; "sum" is plain kernel time over all streams.

usage: step_budget.py EVENTS.tsv [--mark REGEX] [--skip 5] [--top 45]
"""
import argparse
import collections
import csv
import re
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("tsv")
ap.add_argument("--mark", default=None)
ap.add_argument("--skip", type=int, default=5)
ap.add_argument("--top", type=int, default=45)
a = ap.parse_args()
ev = []
for r in csv.DictReader(open(a.tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
    n = re.sub(r"\(.*", "", re.sub(r"<.*>", "<>", r["name"])).strip()
    ev.append((float(r["start_us"]), float(r["dur_us"]), r["stream"], n, r["grid"]))
counts = collections.Counter(f"{n} [{g}]" for _, _, _, n, g in ev)
if not a.mark:
    print("pass --mark; candidates (count: kernel [grid]):")
    for k, c in sorted(counts.items(), key=lambda x: x[1])[:]:
        if 20 <= c <= 140:
            print(f"  {c}: {k}")
    raise SystemExit
marks = [s for s, d, q, n, g in ev if re.search(a.mark, f"{n} [{g}]")]
spans = [(x, y) for x, y in zip(marks, marks[1:])][a.skip:]
med = st.median(y - x for x, y in spans)
spans = [(x, y) for x, y in spans if abs(y - x - med) < 0.15 * med]
crit, tot, cnt = collections.Counter(), collections.Counter(), collections.Counter()
i, main = 0, collections.Counter()
for s, d, q, n, g in ev:
    main[q] += d
rank = {q: k for k, (q, _) in enumerate(main.most_common())}
for x, y in spans:
    es = [e for e in ev if x <= e[0] < y]
    cur = x
    for s, d, q, n, g in sorted(es, key=lambda e: (e[0], rank[e[2]])):
        k = f"{n} [{g}]"
        tot[k] += d
        cnt[k] += 1
        if s > cur:
            crit["(gap: no kernel running)"] += s - cur
            cur = s
        if s + d > cur:
            crit[k] += s + d - cur
            cur = s + d
N = len(spans)
print(f"{N} steps, median {med/1000:.3f} ms, mean {sum(y-x for x,y in spans)/N/1000:.3f} ms, "
      f"{sum(v for k, v in cnt.items())/N:.0f} launches/step\n")
print("| kernel [grid] | n/step | sum us | critical us |\n|---|---|---|---|")
for k, v in crit.most_common(a.top):
    print(f"| {k[:95]} | {cnt[k]/N:.1f} | {tot[k]/N:.0f} | {v/N:.0f} |")
