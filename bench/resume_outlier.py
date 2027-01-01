#!/usr/bin/env python3
"""The one large single-token difference of r7_f_resume_general (s=6166, prompt 1154, resumed at 1088), repeated, and the same
comparison over random places: biggest |dlogprob| of resumed-vs-cold against cold-vs-cold. Needs specfield + trace replay."""
import json, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref/vllm-image/v1/core")
text = "".join(open(os.path.join(V, f)).read() for f in ("block_pool.py", "kv_cache_coordinator.py", "kv_cache_manager.py"))
S = C.post_json("/tokenize", {"model": C.MODEL, "prompt": text, "add_special_tokens": False})["tokens"]
G, k = C.nonce("ro"), 0
def ask(s, a, n, salt):
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": S[s:s + a], "max_tokens": n, "temperature": 0, "ignore_eos": True, "cache_salt": salt,
        "vllm_xargs": {"trace": S[s + a:s + a + n]}, "return_token_ids": True, "logprobs": 1})
    return r["choices"][0]["logprobs"]["token_logprobs"], (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
def new():
    global k; k += 1; return f"{G}{k}"
s, b = 6166, 1154
cold = [ask(s, b, 32, new())[0] for _ in range(8)]
res = []
for a in (1088, 1089, 1090, 1105, 1089, 1090, 1089, 1090):
    t = new(); ask(s, a, 1, t); w, c = ask(s, b, 32, t); res.append((a, c, w))
j = max(range(32), key=lambda i: max(abs(w[i] - c[i]) for _, _, w in res for c in cold))
print("token", j, "cold", [round(c[j], 2) for c in cold], "resumed", [(a, c, round(w[j], 2)) for a, c, w in res])
long = ask(s, b + 20, 12, new())[0]
rng = random.Random(11); rc, cc, dn = [], [], []
for _ in range(60):
    s = rng.randrange(0, len(S) - 9000); B = 1088 * rng.randrange(1, 4); a = B + rng.choice((1, 2, 17)); b = a + rng.choice((1, 30, 65))
    t = new(); ask(s, a, 1, t); w, hit = ask(s, b, 32, t); c, _ = ask(s, b, 32, new()); c2, _ = ask(s, b, 32, new())
    rc.append(max(abs(x - y) for x, y in zip(w, c))); cc.append(max(abs(x - y) for x, y in zip(c2, c))); dn.append(st.mean(c) - st.mean(w))
q = lambda v: [round(x, 2) for x in sorted(v)[-6:]]
print("60 places: largest per case, resumed-cold", q(rc), "median", round(st.median(rc), 3), "| cold-cold", q(cc), "median", round(st.median(cc), 3), "| mean dNLL", round(st.mean(dn), 5))
