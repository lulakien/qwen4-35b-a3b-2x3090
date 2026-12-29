#!/usr/bin/env python3
"""Flatten the GPU events of a torch-profiler trace to a small TSV (a few MB instead of GBs of parsed JSON).

usage: trace_events.py TRACE.json[.gz] OUT.tsv
columns: start_us (from the first GPU event), dur_us, stream, cat, grid, block, bytes, name (sorted by start)
"""
import gzip
import json
import sys

src, dst = sys.argv[1:3]
with (gzip.open if src.endswith(".gz") else open)(src, "rt") as f:
    tr = json.load(f)
ev = tr["traceEvents"] if isinstance(tr, dict) else tr
gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
gpu.sort(key=lambda e: e["ts"])
t0 = gpu[0]["ts"]
with open(dst, "w") as out:
    out.write("start_us\tdur_us\tstream\tcat\tgrid\tblock\tbytes\tname\n")
    for e in gpu:
        a = e.get("args", {})
        dim = lambda k: "x".join(map(str, a[k])) if isinstance(a.get(k), list) else ""
        out.write(f"{e['ts'] - t0:.3f}\t{e.get('dur', 0):.3f}\t{a.get('stream', '')}\t{e['cat']}\t{dim('grid')}\t"
                  f"{dim('block')}\t{a.get('bytes', '')}\t{e['name'].replace(chr(9), ' ')[:160]}\n")
