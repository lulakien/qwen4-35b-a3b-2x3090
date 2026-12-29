#!/usr/bin/env python3
"""Do speculative-decode states stay right? Generates greedily with logprobs, then re-scores the same tokens as a
prompt (one prefill, no speculative states) and compares logprobs. A wrong recurrent state after a rejected draft, a
block boundary, a mixed batch, a prefix-cache hit or a preemption shows up as a large gap from that token on.
usage: python3 bench/spec_state_check.py --out FILE [--port-independent options from common.py]"""
import argparse, json, os, sys, threading, time, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import logprob_ref as L

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=1200)
ap.add_argument("--conc", type=int, default=6)
a = ap.parse_args()


def tok(text):
    r = C.tokenize(text)
    return r["tokens"] if isinstance(r, dict) else r


def gen(ids, n, salt):
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": ids, "max_tokens": n, "min_tokens": n, "temperature": 0,
                                        "ignore_eos": True, "logprobs": 1, "return_token_ids": True, "cache_salt": salt})
    c = r["choices"][0]
    u = r["usage"].get("prompt_tokens_details") or {}
    return c["token_ids"], c["logprobs"]["token_logprobs"], u.get("cached_tokens") or 0


def rescore(ids, start):
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                        "prompt_logprobs": 1, "cache_salt": uuid.uuid4().hex})
    p = r["choices"][0]["prompt_logprobs"]
    return [p[i][str(ids[i])]["logprob"] for i in range(start, len(ids))]


def compare(name, prompt, out, lp, extra=None):
    ref = rescore(prompt + out, len(prompt))
    d = [abs(x - y) for x, y in zip(lp, ref)]
    q = sorted(d)
    k = max(1, len(d) // 4)
    row = dict(case=name, prompt=len(prompt), n=len(d), mean=sum(d) / len(d), p99=q[int(.99 * len(q))], max=q[-1],
               head50=sum(d[:50]) / len(d[:50]), quarters=[round(sum(d[i:i + k]) / len(d[i:i + k]), 4) for i in range(0, k * 4, k)], **(extra or {}))
    print(json.dumps(row), flush=True)
    return row


corpus = list(L.corpus().items())
texts = [tok(t) for _, t in corpus]
code = tok("Write a complete Python module implementing an LRU cache, a B-tree and a priority queue, with tests.\n```python\n")
rows = []
for i, ids in enumerate([code, texts[0][:300]]):  # single stream across several state blocks
    o, lp, _ = gen(ids, a.n * 2, uuid.uuid4().hex)
    rows.append(compare(f"single{i}", ids, o, lp))
# concurrent, staggered arrivals with short and long prompts: verify rows share batches with prefill rows
res = {}


def work(i):
    base = texts[i % len(texts)]
    ids = (base * 20)[: [120, 5000, 700, 9000, 40, 2500, 1300, 300][i % 8]]
    time.sleep(0.35 * i)
    res[i] = (ids, *gen(ids, a.n, uuid.uuid4().hex))


th = [threading.Thread(target=work, args=(i,)) for i in range(a.conc)]
[t.start() for t in th]; [t.join() for t in th]
for i in sorted(res):
    ids, o, lp, _ = res[i]
    rows.append(compare(f"conc{i}", ids, o, lp))
# multi-turn: the second turn hits states saved while decoding the first
salt = uuid.uuid4().hex
ids = code + texts[1][:1000]
prev = 0
for turn in range(4):
    o, lp, cached = gen(ids, a.n, salt)
    # cached > the previous prompt: this turn resumed at a state block saved while generating the previous answer
    rows.append(compare(f"turn{turn}", ids, o, lp, dict(cached=cached, resumed_in_generation=cached > prev > 0)))
    prev = len(ids)
    ids = ids + o + tok("\nNow continue with the next part.\n")
json.dump(rows, open(a.out, "w"), indent=1)
print(json.dumps(dict(all_mean=sum(r["mean"] * r["n"] for r in rows) / sum(r["n"] for r in rows), worst_p99=max(r["p99"] for r in rows))))
