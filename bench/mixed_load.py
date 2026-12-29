#!/usr/bin/env python3
"""Long prefills under load: are prompt logprobs still right when several cold long prompts arrive together while other
requests decode? (Single-request tests never batch two prefills or mix prefill rows with decode rows.)

record: score each prompt ALONE -> reference file.   compare: score them all at once, with decode streams running, and
report mean |dlogprob| per prompt against the reference; run compare on the base config too for the noise floor.
usage: mixed_load.py record --ref R.json | compare --ref R.json --out O.json   [--n 4] [--chars 60000] [--decoders 2]
"""
import argparse
import json
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import logprob_ref as L  # noqa: E402


def prompts(n, chars):
    out = {}
    for i in range(n):  # different repos and lengths, so chunks of the prompts never line up
        out[f"p{i}"] = (f"# project {i}\n" + C.repo_corpus(seed=100 + i))[: chars - i * 7919]
    return out


def decoder(stop, log):
    while not stop.is_set():
        t = time.time()
        r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": f"{t} Write a long story about a harbour.\n",
                                            "max_tokens": 400, "ignore_eos": True, "temperature": 0.7})
        log.append((r["usage"]["completion_tokens"], time.time() - t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "compare"])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--chars", type=int, default=60000)
    ap.add_argument("--decoders", type=int, default=2)
    a = ap.parse_args()
    ps = prompts(a.n, a.chars)
    if a.mode == "record":
        json.dump({k: L.score(v) for k, v in ps.items()}, open(a.ref, "w"))
        print("recorded", a.ref)
        return
    ref = json.load(open(a.ref))
    stop, log = threading.Event(), []
    ds = [threading.Thread(target=decoder, args=(stop, log)) for _ in range(a.decoders)]
    [d.start() for d in ds]
    time.sleep(1.5)
    t = time.time()
    with ThreadPoolExecutor(a.n) as ex:
        got = dict(zip(ps, ex.map(L.score, ps.values())))
    wall = time.time() - t
    stop.set()
    [d.join() for d in ds]
    rows = {}
    for k in ps:
        x, y = ref[k]["logprobs"], got[k]["logprobs"]
        assert len(x) == len(y), (k, len(x), len(y))
        d = [abs(p - q) for p, q in zip(x, y) if p is not None and q is not None]
        rows[k] = {"tokens": len(x), "mean_abs_dlogprob": st.mean(d), "max": max(d),
                   "nll_ref": -st.mean(p for p in x if p is not None), "nll": -st.mean(q for q in y if q is not None)}
        print(k, {m: round(v, 4) for m, v in rows[k].items()})
    print(f"wall {wall:.2f} s for {sum(r['tokens'] for r in rows.values())} prompt tokens; decode requests finished {len(log)}")
    if a.out:
        json.dump({"rows": rows, "wall_s": wall, "decode": log}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
