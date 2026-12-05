#!/usr/bin/env python3
"""Acceptance length on the HELD-OUT drafter prompts (prompts/eval.jsonl from prep_prompts.py), per domain
(chat = prose, code, agent) and thinking mode: the in-distribution complement to bench/spec_al_bench.py
(model-card sets) and bench/decode_ab.py (2 fixed prompts, single-stream speed).

AL = 1 + accepted / drafts from the server's /metrics delta over each (domain, mode) cell, the same pooled
definition spec_al_bench.py uses; cells run one after another (the counters are server-global). Greedy by
default, so the base and fine-tuned drafters see identical target outputs and the comparison isolates the
drafter. Run it against both builds with the same --n / --seed and compare the JSON files.

usage: eval_al.py --out results/drafter_ft/eval_al_<label>.json [--n 24] [--concurrency 8] [--max-tokens 1024]
                  [--thinking both|on|off|record] [--domains chat,code,agent] [--reps 1]
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default=os.path.expanduser("~/ai/data/drafter/prompts/eval.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24, help="prompts per domain")
    ap.add_argument("--domains", default="chat,code,agent")
    ap.add_argument("--thinking", choices=("both", "on", "off", "record"), default="both")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    by_dom = {}
    for line in open(a.prompts):
        r = json.loads(line)
        by_dom.setdefault(r["domain"], []).append(r)
    rng = random.Random(a.seed)
    cells = []
    for d in a.domains.split(","):
        recs = sorted(by_dom.get(d, []), key=lambda r: r["id"])
        rng.shuffle(recs)
        recs = recs[: a.n]
        modes = {"both": [False, True], "on": [True], "off": [False], "record": [None]}[a.thinking]
        for m in modes:
            cells.append((d, m, recs))

    def one(rec, thinking):
        t = bool(rec.get("thinking")) if thinking is None else thinking
        r = C.chat_once(rec["messages"], max_tokens=a.max_tokens, temperature=0.0, thinking=t,
                        tools=rec.get("tools"))
        return r["usage"].get("completion_tokens", 0), r["finish_reason"]

    rows = []
    for rep in range(a.reps):
        for d, m, recs in cells:
            before = C.metrics_snapshot()
            t0 = time.time()
            with cf.ThreadPoolExecutor(a.concurrency) as ex:
                res = list(ex.map(lambda r: one(r, m), recs))
            wall = time.time() - t0
            spec = C.metrics_block(before, C.metrics_snapshot())["spec_decode"]
            toks = sum(t for t, _ in res)
            row = {"domain": d, "thinking": {None: "record", True: "on", False: "off"}[m], "rep": rep,
                   "calls": len(res), "completion_tokens": toks, "wall_s": round(wall, 2),
                   "aggregate_tok_s": round(toks / wall, 1), "truncated": sum(f == "length" for _, f in res),
                   "mean_acceptance_length": spec["mean_acceptance_length"],
                   "per_pos_accept_rate": spec["per_pos_accept_rate"], "drafts": spec["drafts"]}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("domain", "thinking", "rep", "mean_acceptance_length",
                                                   "aggregate_tok_s", "completion_tokens")}), flush=True)
    C.write_result(a.out, {"rows": rows, "prompts": a.prompts}, a)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
