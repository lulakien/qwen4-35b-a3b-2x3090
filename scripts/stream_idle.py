#!/usr/bin/env python3
"""Per-stream busy time of a torch-profiler trace (rank 0): span, busy union per stream, and the compute
stream's idle gaps (the stream with the most kernel time), bucketed by what ran right before the gap."""
import collections, gzip, json, re, sys
tr = json.load(gzip.open(sys.argv[1], "rt"))
ev = tr["traceEvents"] if isinstance(tr, dict) else tr
gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
t0 = min(e["ts"] for e in gpu); t1 = max(e["ts"] + e["dur"] for e in gpu)
by = collections.defaultdict(list)
for e in gpu:
    by[(e["pid"], e["tid"])].append(e)
def union(es):
    es = sorted(es, key=lambda e: e["ts"]); tot = 0; cur_s = cur_e = None
    for e in es:
        s, f = e["ts"], e["ts"] + e["dur"]
        if cur_e is None or s > cur_e:
            if cur_e is not None: tot += cur_e - cur_s
            cur_s, cur_e = s, f
        else: cur_e = max(cur_e, f)
    if cur_e is not None: tot += cur_e - cur_s
    return tot
print(f"span {(t1 - t0) / 1e3:.1f} ms")
main = max(by, key=lambda k: sum(e["dur"] for e in by[k] if e.get("cat") == "kernel"))
for k, es in sorted(by.items(), key=lambda kv: -len(kv[1])):
    print(f"stream {k}: n={len(es)} busy {union(es) / 1e3:.1f} ms {'<- compute' if k == main else ''}")
es = sorted(by[main], key=lambda e: e["ts"])
gaps = collections.Counter(); cnt = collections.Counter(); big = 0
for a, b in zip(es, es[1:]):
    g = b["ts"] - (a["ts"] + a["dur"])
    if g > 20:  # us
        name = re.sub(r"<.*", "", a["name"])[:60]
        nxt = re.sub(r"<.*", "", b["name"])[:40]
        gaps[(name, nxt)] += g; cnt[(name, nxt)] += 1; big += g
print(f"compute stream idle (gaps > 20 us) {big / 1e3:.1f} ms; busy {union(es) / 1e3:.1f} ms")
for k, v in gaps.most_common(12):
    print(f"  {v / 1e3:7.1f} ms  n={cnt[k]:4d}  after {k[0]!r} before {k[1]!r}")
