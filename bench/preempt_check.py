#!/usr/bin/env python3
"""Do requests that vLLM preempts (KV pool too small, state dropped and rebuilt) still get the right logprobs?

Several requests with forced outputs (trace replay, so every token's logprob is known) run at once on a server whose pool
cannot hold them all. Each token's logprob is compared with a prefill scoring of the same text, before and after load.
Boot with a small pool, e.g. MAXLEN=32768 VLLM_EXTRA=--enable-trace-replay,--kv-cache-memory-bytes=<~40K tokens>.
Fails if nothing was preempted. Run it on a build without the change too: decode-vs-prefill differences are not zero.
usage: preempt_check.py [--n 6] [--prompt 4000] [--out-tokens 8000] [--out F.json]"""
import argparse, json, os, re, statistics as st, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=6); ap.add_argument("--prompt", type=int, default=4000)
ap.add_argument("--out-tokens", type=int, default=8000); ap.add_argument("--out", default=""); a = ap.parse_args()


def preemptions():
    t = urllib.request.urlopen(C.BASE + "/metrics").read().decode()
    return sum(float(x) for x in re.findall(r"^vllm:num_preemptions_total\S* (\S+)", t, re.M))


text = C.repo_corpus(seed=77)
S = C.post_json("/tokenize", {"model": C.MODEL, "prompt": text, "add_special_tokens": False})["tokens"]
L = a.prompt + a.out_tokens
assert len(S) > L + 1000 * a.n, len(S)
seqs = [S[i * 1000:i * 1000 + L] for i in range(a.n)]
G = C.nonce("pc")


def prefill(i):
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": seqs[i], "max_tokens": 1, "temperature": 0,
                                        "prompt_logprobs": 0, "cache_salt": f"{G}p{i}"})
    p = r["choices"][0]["prompt_logprobs"]
    return [p[j][str(seqs[i][j])]["logprob"] for j in range(a.prompt, L)]


def decode(i, salt):
    want = seqs[i][a.prompt:]
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": seqs[i][:a.prompt], "max_tokens": len(want), "temperature": 0,
                                        "ignore_eos": True, "logprobs": 0, "vllm_xargs": {"trace": want}, "return_token_ids": True,
                                        "cache_salt": f"{G}{salt}{i}"}, timeout=1200)
    c = r["choices"][0]
    assert c["token_ids"] == want, "trace not followed"
    return c["logprobs"]["token_logprobs"]


def stats(x, y):
    d = [abs(p - q) for p, q in zip(x, y)]
    w = 500
    return dict(mean=st.mean(d), worst_window=max(st.mean(d[k:k + w]) for k in range(0, len(d) - w + 1, w)), max=max(d), dnll=st.mean(y) - st.mean(x))


ref = [prefill(i) for i in range(a.n)]
p0 = preemptions(); alone = decode(0, "alone"); p1 = preemptions()
print("alone     ", {k: round(v, 5) for k, v in stats(alone, ref[0]).items()}, "preemptions", p1 - p0)
t = time.time()
with ThreadPoolExecutor(a.n) as ex:
    got = list(ex.map(lambda i: decode(i, "load"), range(a.n)))
n = preemptions() - p1
rows = [stats(g, r) for g, r in zip(got, ref)]
for i, r in enumerate(rows):
    print(f"together {i}", {k: round(v, 5) for k, v in r.items()})
print(f"preemptions {n:.0f}, wall {time.time() - t:.0f} s, mean |dlogprob| {st.mean(r['mean'] for r in rows):.5f}, worst 500-token window {max(r['worst_window'] for r in rows):.5f}")
if a.out:
    json.dump(dict(alone=stats(alone, ref[0]), rows=rows, preemptions=n), open(a.out, "w"), indent=1)
sys.exit(0 if n else 3)
