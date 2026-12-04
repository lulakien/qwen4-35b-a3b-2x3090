"""Identical requests with fresh cache salts (prompt_logprobs, max_tokens 1); prints per-position logprob spread.
usage: BASE=http://127.0.0.1:8020 python3 patches/detprobe/client.py [reps]"""
import os, sys, uuid
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench"))
import common as C

TEXT = ("The quick brown fox jumps over the lazy dog while the engineer reads a "
        "long log file and wonders why the numbers keep changing between runs.")
ids = C.tokenize(TEXT)
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 4
print("tokenized", len(ids), ids[:27], flush=True)


def one(n):
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": ids[:n], "max_tokens": 1, "temperature": 0,
                                         "prompt_logprobs": 1, "cache_salt": uuid.uuid4().hex})
    plp = r["choices"][0]["prompt_logprobs"]
    return [d.get(str(ids[p]), {}).get("logprob") if d else None for p, d in enumerate(plp)]


for n in (8, 27):
    lps = [one(n) for _ in range(reps if n == 27 else 3)]
    spread = [max(x[p] for x in lps) - min(x[p] for x in lps) for p in range(1, n)]
    print("T=%d exact positions %d/%d max spread %.4f" % (n, sum(s == 0 for s in spread), len(spread), max(spread)),
          flush=True)
