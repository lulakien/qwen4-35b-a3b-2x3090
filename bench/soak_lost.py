#!/usr/bin/env python3
"""Lost caches in bench/soak.py outputs: a turn whose chat grew but whose cached tokens are > 5,000 below its previous prompt.
usage: soak_lost.py soak1.json [soak2.json ...]"""
import json, sys
for f in sys.argv[1:]:
    turns = [t for t in json.load(open(f))["turns"] if not t["error"]]; prev, lost = {}, []
    for t in sorted(turns, key=lambda t: t["t"]):
        p = prev.get(t["session"], 0)
        if p and t["ctx"] > p and (t["cached"] or 0) < p - 5000:
            lost.append((t["session"], t["ctx"], t["cached"], round(t["ttft_s"], 1)))
        prev[t["session"]] = t["ctx"]
    print(f"{f}: turns {len(turns)}, lost caches {len(lost)} (session, prompt, cached, TTFT s): {lost}")
