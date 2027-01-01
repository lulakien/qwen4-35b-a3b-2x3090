#!/usr/bin/env python3
"""Step time per verify width and number of running requests, measured from the client on recorded text (forced tokens).
Needs a server booted with trace replay, overlay `dynk`, every width captured and QWEN4_DYNK_CTL (scripts/job_tune.sh).
usage: step_cost.py CTLFILE TURNS.json[,..] --modes off,2,3,4,5,6,7 --n 1,2,4 --out cost.json"""
import argparse, json, os, sys, threading, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("ctl"); ap.add_argument("turns"); ap.add_argument("--modes", default="off,2,3,4,5,6,7")
ap.add_argument("--n", default="1,2,4"); ap.add_argument("--steps", type=int, default=150); ap.add_argument("--out", required=True); a = ap.parse_args()
turns = [t for f in a.turns.split(",") for t in json.load(open(f))["turns"] if len(t["prompt_ids"]) < 6000]
text = [x for t in turns for x in t["output_ids"]]
L = a.steps * 4 + 64
prompts = [turns[i * 7 % len(turns)]["prompt_ids"][:3000] for i in range(8)]


def set_mode(m):
    time.sleep(0.4)            # change the file only while the server is idle: both ranks must read it before the same step
    with open(a.ctl, "w") as fh: fh.write(m)
    time.sleep(0.1)


def one(i, out, salt, gate):
    tr = text[i * 9001 % (len(text) - L):][:L]
    gate.wait()
    _, ev = C._sse_events("/v1/completions", {"model": C.MODEL, "prompt": prompts[i], "max_tokens": L, "temperature": 0, "stream": True, "ignore_eos": True,
                          "return_token_ids": True, "cache_salt": salt, "vllm_xargs": {"trace": tr}}, "completion")
    got = [(ts, c["token_ids"]) for ts, e in ev for c in e.get("choices") or [] if c.get("token_ids")]
    assert [x for _, t in got for x in t] == tr, "trace mismatch"
    out[i] = [ts for ts, _ in got]


res = {}
for rep in range(2):
    modes = a.modes.split(",")
    for m in (modes if rep == 0 else modes[::-1]):
        set_mode(m)
        for n in (int(x) for x in a.n.split(",")):
            out, gate = {}, threading.Barrier(n)
            th = [threading.Thread(target=one, args=(i, out, "cost", gate)) for i in range(n)]   # prompts stay cached
            [t.start() for t in th]; [t.join() for t in th]
            lo, hi = max(x[3] for x in out.values()), min(x[-1] for x in out.values())  # all n running
            g = [y - x for v in out.values() for x, y in zip(v, v[1:]) if x >= lo and y <= hi]
            res.setdefault(str(n), {}).setdefault(m, []).append(round(1e3 * float(np.median(g)), 3))
for n, r in res.items(): print("n", n, {m: v for m, v in r.items()}, flush=True)
json.dump(res, open(a.out, "w"))
