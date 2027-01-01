#!/usr/bin/env python3
"""Is a resumed prefix-cache state right? The same tokens S[s:s+b] are asked four ways and the logprobs of the next 32 forced
tokens (trace replay keeps the real logprobs) compared:
  D  after a request whose OUTPUT crossed the block boundary B in decode (speculative steps, drafts accepted/rejected against S)
  P  after a request whose PROMPT ended at B+1 (control: checkpoint written by a prefill)
  C1, C2  cold (fresh cache_salt), twice (C2 = reference noise)
b = B + gap, so gap says how many tokens after the resume point the comparison starts.
usage: resume_check.py --bs 1152 --gaps 1,64,600 [--cases 16] [--unit 64: also prompt-end hits at 64-token offsets] [--out f.json]"""
import argparse, json, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--bs", type=int, default=1152); ap.add_argument("--gaps", default="1,64,600")
ap.add_argument("--cases", type=int, default=16); ap.add_argument("--unit", type=int, default=0); ap.add_argument("--delete", default="", help="e.g. 2,7,32: cold prompts with that many tokens before B removed (rough positive control)"); ap.add_argument("--out", default=""); a_ = ap.parse_args()
V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref/vllm-image/v1/core")
text = "".join(open(os.path.join(V, f)).read() for f in ("block_pool.py", "kv_cache_coordinator.py", "kv_cache_manager.py"))
S = C.post_json("/tokenize", {"model": C.MODEL, "prompt": text, "add_special_tokens": False})["tokens"]
B0, G, rng = a_.bs, C.nonce("rc"), random.Random(5)
def ask(s, a, n, salt, lp=False):
    want = S[s + a:s + a + n]
    body = {"model": C.MODEL, "prompt": S[s:s + a], "max_tokens": n, "temperature": 0, "ignore_eos": True, "cache_salt": salt,
            "vllm_xargs": {"trace": want}, "return_token_ids": True}
    if lp: body["logprobs"] = 1
    r = C.post_json("/v1/completions", body); c = r["choices"][0]
    assert c["token_ids"] == want, "trace not followed"
    top = [max(d, key=d.get) for d in c["logprobs"]["top_logprobs"]] if lp else None
    return (c["logprobs"]["token_logprobs"] if lp else None), top, ((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
rows, k = [], 0
def compare(kind, s, b, prime, gap):
    global k; k += 1; t = f"{G}{k}"
    prime(t); w, tw, cw = ask(s, b, 32, t, True); c, tc, cc = ask(s, b, 32, t + "c", True); assert cc == 0
    c2, t2, _ = ask(s, b, 32, t + "d", True)
    rows.append(dict(kind=kind, gap=gap, s=s, b=b, cached=cw, d=st.mean(abs(x - y) for x, y in zip(w, c)), mx=max(abs(x - y) for x, y in zip(w, c)),
                     noise=st.mean(abs(x - y) for x, y in zip(c2, c)), dnll=st.mean(c) - st.mean(w), flips=sum(x != y for x, y in zip(tw, tc)), nflips=sum(x != y for x, y in zip(t2, tc))))
for i in range(a_.cases):
    B = B0 * (1 + i % 4); s = rng.randrange(0, len(S) - B - 6000); a = B - rng.randrange(20, 120)
    for gap in (int(x) for x in a_.gaps.split(",")):
        n = B - a + rng.randrange(8, 90)
        compare("D", s, B + gap, lambda t: ask(s, a, n, t), gap); rows[-1]["B"] = B
        compare("P", s, B + gap, lambda t: ask(s, B + 1, 1, t), gap); rows[-1]["B"] = B
        for n in (int(x) for x in a_.delete.split(",") if x):
            k += 1; cold = S[s:s + B + gap]; want = S[s + B + gap:s + B + gap + 32]; L = []
            for j, p in enumerate((cold, S[s:s + B - n] + S[s + B:s + B + gap])):
                r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": p, "max_tokens": 32, "temperature": 0, "ignore_eos": True, "cache_salt": f"{G}x{k}{j}",
                                "logprobs": 1, "vllm_xargs": {"trace": want}, "return_token_ids": True})["choices"][0]
                assert r["token_ids"] == want; L.append((r["logprobs"]["token_logprobs"], [max(d, key=d.get) for d in r["logprobs"]["top_logprobs"]]))
            (c, tc), (w, tw) = L
            rows.append(dict(kind=f"X{n}", gap=gap, s=s, b=B + gap, B=B, cached=B, noise=0.0, nflips=0, d=st.mean(abs(x - y) for x, y in zip(w, c)),
                             mx=max(abs(x - y) for x, y in zip(w, c)), dnll=st.mean(c) - st.mean(w), flips=sum(x != y for x, y in zip(tw, tc))))
if a_.unit:
    for i in range(24):                     # prompt-end hits at many offsets: around 64 and block multiples, and random
        base = rng.choice((a_.unit * rng.randrange(3, 70), B0 * rng.randrange(1, 4))); a = base + rng.choice((-1, 0, 1, 2, 17))
        s = rng.randrange(0, len(S) - 12000); compare("P64", s, a + rng.choice((1, 30, 63, 64, 65, 400)), lambda t: ask(s, a, 1, t), -1); rows[-1]["B"] = a // a_.unit * a_.unit
print("kind gap | cases, hit exactly at B, hit elsewhere/none | mean |dlogprob| resumed-cold, cold-cold | worst token | dNLL resumed-cold | argmax flips resumed, cold (of 32*cases)")
for key in sorted({(r["kind"], r["gap"]) for r in rows}):
    for at in (True, False):
        x = [r for r in rows if (r["kind"], r["gap"]) == key and (r["cached"] == r["B"]) == at]
        if x: print(f"{key[0]:4s}{key[1]:5d} | {len(x):3d} {'at B     ' if at else 'other ' + str(sorted({r['cached'] - r['B'] for r in x})[:4])} | {st.mean(r['d'] for r in x):.5f} (median {st.median(r['d'] for r in x):.5f}) {st.mean(r['noise'] for r in x):.5f} | "
                    f"{max(r['mx'] for r in x):.4f} | {st.mean(r['dnll'] for r in x):+.5f} | {sum(r['flips'] for r in x)} {sum(r['nflips'] for r in x)}")
if a_.out: json.dump(rows, open(a_.out, "w"))
