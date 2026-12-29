#!/usr/bin/env python3
"""Compare per-kernel durations between two trace_events.py TSVs (same workload, one change).

usage: kernel_compare.py BASE.tsv NEW.tsv [--min-us 300]    rows: kernel [grid], count, median and mean us, total change
"""
import argparse
import collections
import csv
import re
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("new")
ap.add_argument("--min-us", type=float, default=300)
a = ap.parse_args()


def load(p):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(p), delimiter="\t", quoting=csv.QUOTE_NONE):
        n = re.sub(r"\(.*", "", re.sub(r"<.*>", "<>", r["name"])).strip()
        n = re.sub(r"^cutlass_(?!:)", "", n).split(".")[-1]
        d[f"{n[:60]} [{r['grid']}] s{'' if r['cat'] == 'kernel' else r['cat']}"].append(float(r["dur_us"]))
    return d


b, n = load(a.base), load(a.new)
rows = []
for k in b.keys() & n.keys():
    if sum(b[k]) < a.min_us or len(b[k]) < 10 or len(n[k]) < 10:
        continue
    mb, mn = st.median(b[k]), st.median(n[k])
    rows.append(((mn / mb - 1) * sum(b[k]), k, len(b[k]), len(n[k]), mb, mn, st.mean(b[k]), st.mean(n[k])))
print("| kernel [grid] | n base/new | median us | new | change | mean us | new |\n|---|---|---|---|---|---|---|")
for d, k, cb, cn, mb, mn, ab, an in sorted(rows):
    print(f"| {k} | {cb}/{cn} | {mb:.2f} | {mn:.2f} | {(mn/mb-1)*100:+.1f}% | {ab:.2f} | {an:.2f} |")
only = [(sum(v), k) for k, v in n.items() if k not in b and sum(v) > a.min_us]
print("\nonly in NEW:", [k for _, k in sorted(only, reverse=True)][:12])
