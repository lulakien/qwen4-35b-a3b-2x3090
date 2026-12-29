#!/usr/bin/env python3
"""Cold / warm TTFT per context from agent_stream JSONs: pf_show.py results/*/pf.json"""
import json, statistics as st, sys
for p in sys.argv[1:]:
    d = json.load(open(p))
    o = []
    for c, e in d["contexts"].items():
        cold = [r["ttft_s"] for r in e["cold"]["runs"]]
        warm = [r["ttft_s"] for r in (e.get("warm") or {}).get("runs", [])]
        o.append(f"{c}: cold {st.median(cold):.3f} [{min(cold):.3f}-{max(cold):.3f}] n={len(cold)}"
                 + (f" warm {st.median(warm):.3f}" if warm else ""))
    print(f"{d['label']:24s}", " | ".join(o))
