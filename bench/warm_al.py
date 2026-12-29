#!/usr/bin/env python3
"""Draft acceptance and NLL on forced tokens, cold and after a prefix-cache hit: the same token paths for every server, so
two configs can be compared pairwise (free-running acceptance is too noisy: it depends on the sampled text).
needs --enable-trace-replay and the specfield overlay.  usage: warm_al.py --bs 1152 [--cases 24] [--n 200] --out f.json"""
import argparse, json, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--bs", type=int, default=1152); ap.add_argument("--cases", type=int, default=24)
ap.add_argument("--n", type=int, default=200); ap.add_argument("--out", required=True); a = ap.parse_args()
V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref/vllm-image/v1/core")
text = "".join(open(os.path.join(V, f)).read() for f in ("block_pool.py", "kv_cache_coordinator.py", "kv_cache_manager.py"))
S = C.post_json("/tokenize", {"model": C.MODEL, "prompt": text, "add_special_tokens": False})["tokens"]
G, rng, rows = C.nonce("wa"), random.Random(11), []

def ask(s, m, n, salt):
    want = S[s + m:s + m + n]
    m0 = C.metrics_snapshot()
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": S[s:s + m], "max_tokens": n, "temperature": 0, "ignore_eos": True,
                    "cache_salt": salt, "vllm_xargs": {"trace": want}, "return_token_ids": True, "logprobs": 1})
    c = r["choices"][0]; assert c["token_ids"] == want, "trace not followed"
    d = C.metrics_block(m0, C.metrics_snapshot())["spec_decode"]
    return dict(drafts=d["drafts"], accepted=d["accepted_tokens"], nll=-st.mean(c["logprobs"]["token_logprobs"]),
                cached=(r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

for i in range(a.cases):
    m = a.bs * (1 + i % 3) + rng.randrange(2, 900); s = rng.randrange(0, len(S) - m - a.n - 1)
    rows.append(dict(kind="cold", case=i, **ask(s, m, a.n, f"{G}{i}")))
    rows.append(dict(kind="warm", case=i, **ask(s, m, a.n, f"{G}{i}")))
for k in ("cold", "warm"):
    x = [r for r in rows if r["kind"] == k]
    print(f"{k}: AL {1 + sum(r['accepted'] for r in x) / sum(r['drafts'] for r in x):.3f} over {sum(r['drafts'] for r in x):.0f} steps, "
          f"NLL {st.mean(r['nll'] for r in x):.4f}, cache hits {sum(r['cached'] > 0 for r in x)}/{len(x)}")
json.dump(rows, open(a.out, "w"))
