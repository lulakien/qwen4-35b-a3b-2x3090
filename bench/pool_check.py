#!/usr/bin/env python3
"""KV pool behaviour of a prefix-cache configuration.
A: 12 separate 64K conversations one after another (cold TTFT, 64 output tokens), then which are still cached (newest first)
B: 4 parallel sessions from ~100K tokens, 4 turns each (+200 output, +600 new tokens per turn) in the pool left full by A
C: needles in three 64K documents, asked one turn later (after a prefix hit)
usage: pool_check.py --out f.json"""
import argparse, concurrent.futures as cf, json, os, random, statistics as st, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); a_ = ap.parse_args()
V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref/vllm-image/v1/core")
files = [os.path.join(d, f) for d, _, fs in sorted(os.walk(V)) for f in sorted(fs) if f.endswith(".py")]
text = "".join(open(f).read() for f in files)[:700000]
S = C.post_json("/tokenize", {"model": C.MODEL, "prompt": text, "add_special_tokens": False})["tokens"]
G = C.nonce("pc"); print("tokens", len(S)); assert len(S) > 112000
def ask(p, n, salt):
    body = {"model": C.MODEL, "prompt": p, "max_tokens": n, "temperature": 0, "ignore_eos": True, "cache_salt": salt, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True}
    t0, ev = C._sse_events("/v1/completions", body, "completion"); steps, us = [], {}
    for ts, e in ev:
        us = e.get("usage") or us
        for ch in e.get("choices") or []:
            if ch.get("token_ids"): steps.append((ts - t0, ch["token_ids"]))
    gaps = [y[0] - x[0] for x, y in zip(steps, steps[1:])]
    return dict(ttft=steps[0][0], out=[i for _, s in steps for i in s], step=1e3 * st.median(gaps) if gaps else 0,
                cached=(us.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
def metric(name):
    return sum(float(l.split()[-1]) for l in urllib.request.urlopen(C.BASE + "/metrics").read().decode().split("\n") if l.startswith(name))
res = {}
N, L = 12, 64000
conv = []
for i in range(N):
    r = ask(S[:L], 64, f"{G}a{i}"); assert r["cached"] == 0
    conv.append(S[:L] + r["out"]); res.setdefault("cold64k", []).append((r["ttft"], r["step"]))
hits = [(i, ask(conv[i] + S[L + 500:L + 540], 1, f"{G}a{i}")["cached"]) for i in reversed(range(N))]
print(f"A cold 64K TTFT median {st.median(x for x, _ in res['cold64k']):.3f} s (min {min(x for x, _ in res['cold64k']):.3f}), step at 64K {st.median(x for _, x in res['cold64k']):.2f} ms; "
      f"still cached {sum(h > 60000 for _, h in hits)}/{N}; hits newest first {[h for _, h in hits]}")
res["hits"] = hits
p0 = metric("vllm:num_preemptions_total")
def session(i):
    p, rows = S[:100000 + 37 * i], []
    for t in range(4):
        t0 = time.time(); r = ask(p, 200, f"{G}b{i}"); rows.append((len(p), r["cached"], round(r["ttft"], 3), round(time.time() - t0, 3)))
        p = p + r["out"] + S[100500 + 700 * t:101100 + 700 * t]
    return rows
t0 = time.time()
with cf.ThreadPoolExecutor(4) as ex: b = list(ex.map(session, range(4)))
warm = [r for s in b for r in s[1:]]
print(f"B wall {time.time()-t0:.1f} s; warm turns {len(warm)}, full misses {sum(r[1] < 90000 for r in warm)}, recomputed median {st.median(r[0]-r[1] for r in warm):.0f} tokens, "
      f"warm TTFT median {st.median(r[2] for r in warm):.3f} s; preemptions {metric('vllm:num_preemptions_total')-p0:.0f}")
res["parallel"] = b
rng, ok, tot, ch = random.Random(3), 0, 0, []
for d in range(3):
    body = text[d * 20000: d * 20000 + 235000]; codes = []
    for j, fr in enumerate((0.05, 0.35, 0.7, 0.995)):
        name, code = f"locker {'ABCDEFGHIJKL'[d*4+j]}{rng.randrange(100,999)}", str(rng.randrange(10**6, 10**7)); codes.append((name, code))
        k = body.index("\n", int(len(body) * fr) - 200); body = body[:k] + f"\n# NOTE: the access code of {name} is {code}.\n" + body[k:]
    m = [{"role": "user", "content": body + "\n\nRead this. Just answer OK for now."}]
    kw = dict(model=C.MODEL, temperature=0, cache_salt=f"{G}c{d}", chat_template_kwargs={"enable_thinking": False})
    r = C.post_json("/v1/chat/completions", dict(messages=m, max_tokens=8, **kw)); m.append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
    for name, code in codes:
        r = C.post_json("/v1/chat/completions", dict(messages=m + [{"role": "user", "content": f"What is the access code of {name}? Answer with the number only."}], max_tokens=24, **kw))
        u = r["usage"]; ch.append((u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))
        tot += 1; ok += code in (r["choices"][0]["message"]["content"] or "")
print(f"C needles after a hit {ok}/{tot}; (prompt, cached) {ch}")
res["needles"] = (ok, tot, ch)
if a_.out: json.dump(res, open(a_.out, "w"))
