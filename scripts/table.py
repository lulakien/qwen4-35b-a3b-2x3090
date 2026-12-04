#!/usr/bin/env python3
"""Compact comparison table across results/<label>/ dirs (decode_ab, agent_stream, nll, toolcall, kv pool).
usage: table.py LABEL [LABEL ...]"""
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(label, name):
    p = os.path.join(ROOT, label, name)
    return json.load(open(p)) if os.path.exists(p) else None


def med(v):
    return v.get("median") if isinstance(v, dict) else v


def main():
    rows = []
    for lab in sys.argv[1:]:
        da = load(lab, "decode_ab.json") or {}
        ag = load(lab, "agent_stream.json") or {}
        nl = load(lab, "nll.json") or {}
        tc = load(lab, "toolcall_parity.json") or load(lab, "toolcall.json")
        secs = da.get("sections", {})
        r = {"label": lab}
        for k, short in (("prose_c1_greedy", "prose_g"), ("code_c1_greedy", "code_g"),
                         ("prose_c1_sampled", "prose_s"), ("code_c1_sampled", "code_s")):
            s = secs.get(k)
            if s:
                r[short] = med(s.get("decode_tok_s"))
        for k, short in (("prose_c1_sampled", "AL_prose_s"), ("code_c1_sampled", "AL_code_s")):
            s = secs.get(k)
            if s:
                r[short] = med(s.get("accept_len"))
        for k, short in (("prose_c4_sampled", "c4_prose_agg"), ("code_c4_sampled", "c4_code_agg")):
            s = secs.get(k)
            if s:
                r[short] = s.get("aggregate_tok_s")
        for size, c in ag.get("contexts", {}).items():
            cs, ws = c.get("cold", {}).get("stats", {}), c.get("warm", {}).get("stats", {})
            r[f"{size}_cold_ttft"] = med(cs.get("ttft_s"))
            r[f"{size}_prefill"] = med(cs.get("prefill_tok_s"))
            r[f"{size}_warm_ttft"] = med(ws.get("ttft_s"))
            r[f"{size}_dec"] = med(ws.get("decode_tok_s"))
        r["nll"] = nl.get("mean_nll")
        r["tools"] = None if tc is None else tc.get("ok")
        kv = os.path.join(ROOT, lab, "server.log")
        if os.path.exists(kv):
            m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", open(kv, errors="replace").read())
            r["kv_pool"] = m[-1] if m else None
        rows.append(r)
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        out = []
        for c in cols:
            v = r.get(c)
            out.append("" if v is None else f"{v:.3f}" if isinstance(v, float) and abs(v) < 10
                       else f"{v:.0f}" if isinstance(v, float) else str(v))
        print("| " + " | ".join(out) + " |")


if __name__ == "__main__":
    main()
