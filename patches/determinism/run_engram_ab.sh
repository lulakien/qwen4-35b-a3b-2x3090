#!/usr/bin/env bash
# A/B: same 4 identical requests, ENGRAM=disk (PLE tables read from checkpoint
# per step, no pinned host-RAM table copy) vs the default ram.
set -u
cd /home/eren/ai/qwen4-35b-3090
export FORCE=1 NAME=eng_ab PORT=8022 MTP=2 MNBT=8192
export OVERLAYS=skinny86,hostar_ce,draftw8,qsa86,w8dense,pov
export VLLM_EXTRA="${VLLM_EXTRA:---no-enable-prefix-caching}"
export ENGRAM="${ENGRAM:-disk}"
bash launch/general.sh
for _ in $(seq 1 90); do
  curl -sf -m 2 http://127.0.0.1:8022/v1/models >/dev/null 2>&1 && { echo "ready"; break; }
  sleep 5
done
BASE=http://127.0.0.1:8022 python3 - <<'PY'
import sys, uuid
sys.path.insert(0, "bench")
import common as C
TEXT = ("The quick brown fox jumps over the lazy dog while the engineer reads a "
        "long log file and wonders why the numbers keep changing between runs.")
ids = C.tokenize(TEXT)
print("tokenized", len(ids), flush=True)
def one(n, salt):
    r = C.post_json("/v1/completions", {
        "model": C.MODEL, "prompt": ids[:n], "max_tokens": 1,
        "temperature": 0, "prompt_logprobs": 1, "cache_salt": salt})
    plp = r["choices"][0]["prompt_logprobs"]
    return [d.get(str(ids[p]), {}).get("logprob") if d else None
            for p, d in enumerate(plp)]
one(8, "warm-" + uuid.uuid4().hex)
lps = [one(27, "ab-" + uuid.uuid4().hex) for _ in range(4)]
for i, lp in enumerate(lps):
    print("req", i, "pos1", lp[1], "pos9", lp[9], "pos20", lp[20], flush=True)
for p in (1, 9, 20):
    vals = [x[p] for x in lps if x[p] is not None]
    print("pos%d spread" % p, max(vals) - min(vals), flush=True)
same = all(x == lps[0] for x in lps)
print("ALL_IDENTICAL", same, flush=True)
PY
NAME=eng_ab bash launch/stop.sh
docker rm -f eng_ab >/dev/null 2>&1
