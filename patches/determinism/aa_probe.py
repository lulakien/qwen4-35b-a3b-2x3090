#!/usr/bin/env python3
"""Two teacher-forced logprob passes over the same texts against a *running*
server, with a fresh `cache_salt` per pass so prefix caching cannot shift the
returned positions, then the same alignment as bench/logprob_ref.py.

  python3 aa_probe.py --out results/aa_probe.json [--passes 2] [--texts 3]

Writes {"pass0": {"texts": {...}}, "pass1": {...}} in logprob_ref.py's record
format, so aa_profile.py can diff the two passes.
"""

import argparse
import json
import os
import sys
import uuid

BENCH = "/home/eren/ai/qwen4-35b-3090/bench"
sys.path.insert(0, BENCH)

import common as C  # noqa: E402
import logprob_ref as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--texts", type=int, default=0, help="limit corpus size")
    a = ap.parse_args()

    corpus = L.corpus()
    if a.texts:
        corpus = dict(list(corpus.items())[: a.texts])

    orig = C.post_json
    sink = {}

    def post(path, payload, **kw):
        if path == "/v1/completions":
            payload = dict(payload)
            payload["cache_salt"] = sink["salt"]
        return orig(path, payload, **kw)

    C.post_json = post
    out = {}
    for p in range(a.passes):
        sink["salt"] = f"aaprobe-{uuid.uuid4().hex}"  # no hits, ever
        out[f"pass{p}"] = {"texts": {name: L.score(text)
                                     for name, text in corpus.items()}}
        print(f"pass {p} done ({sink['salt']})", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
