#!/usr/bin/env python3
"""Median decode step time (ms, inter-chunk p50 over c1 runs) per decode_ab section; robust to acceptance noise.
usage: steptime.py LABEL [LABEL ...]"""
import json, statistics as st, sys
labels = sys.argv[1:]
rows = {}
for l in labels:
    d = json.load(open(f"results/{l}/decode_ab.json"))["sections"]
    for name, s in d.items():
        if "_c1_" not in name:
            continue
        v = [r["chunk"]["inter_chunk_ms"]["p50"] for r in s["runs"] if r.get("chunk")]
        rows.setdefault(name, {})[l] = st.median(v) if v else None
print("| section | " + " | ".join(labels) + " |")
print("|---|" + "---|" * len(labels))
for name, r in rows.items():
    print(f"| {name} | " + " | ".join(f"{r.get(l):.3f}" if r.get(l) else "" for l in labels) + " |")
