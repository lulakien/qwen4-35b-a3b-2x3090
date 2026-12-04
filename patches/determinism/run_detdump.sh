#!/usr/bin/env bash
# One detdump session: general profile + detdump last, 3 identical 28-token
# prefill requests with fresh cache salts, then pull the dumps and stop.
# Run under: flock /tmp/qwen4-gpu.lock patches/determinism/run_detdump.sh
set -u
cd /home/eren/ai/qwen4-35b-3090
export FORCE=1 NAME=det_dump PORT=8021 MTP=2 MNBT=8192
export OVERLAYS=skinny86,hostar_ce,draftw8,qsa86,w8dense,pov,detdump
export VLLM_EXTRA=--no-enable-prefix-caching
export EXTRA_ENV="-e VLLM_DETDUMP=/tmp/detdump -e VLLM_DETDUMP_LO=16 -e VLLM_DETDUMP_HI=64 -e VLLM_DETDUMP_STEPS=3"

rm -rf results/detdump
bash launch/general.sh
for _ in $(seq 1 90); do
  curl -sf -m 2 http://127.0.0.1:8021/v1/models >/dev/null 2>&1 && { echo "ready"; break; }
  sleep 5
done
docker logs det_dump 2>&1 | grep -i "detdump" | head -3

BASE=http://127.0.0.1:8021 python3 - <<'PY'
import sys, uuid
sys.path.insert(0, "bench")
import common as C

TEXT = ("The quick brown fox jumps over the lazy dog while the engineer reads a "
        "long log file and wonders why the numbers keep changing between runs.")
ids = C.tokenize(TEXT)
print("tokenized", len(ids), "ids0-5", ids[:6], "ids20-23", ids[20:24], flush=True)


def one(n, salt):
    r = C.post_json("/v1/completions", {
        "model": C.MODEL, "prompt": ids[:n], "max_tokens": 1,
        "temperature": 0, "prompt_logprobs": 1, "cache_salt": salt})
    plp = r["choices"][0]["prompt_logprobs"]
    return [d.get(str(ids[p]), {}).get("logprob") if d else None
            for p, d in enumerate(plp)]


one(8, "warm-" + uuid.uuid4().hex)          # warmup step (different T)
lps = []
for i in range(3):
    lp = one(27, "dump-" + uuid.uuid4().hex)
    lps.append(lp)
    print("req", i, "pos1", lp[1], "pos9", lp[9], flush=True)
print("pos1 spread", max(x[1] for x in lps) - min(x[1] for x in lps), flush=True)
PY

mkdir -p results/detdump
docker cp det_dump:/tmp/detdump/. results/detdump/ 2>&1 | tail -2 || \
  docker logs det_dump 2>&1 | tail -20
du -sh results/detdump 2>/dev/null; ls results/detdump/r0 2>/dev/null | head
NAME=det_dump bash launch/stop.sh
docker rm -f det_dump >/dev/null 2>&1
sleep 2
docker ps --format '{{.Names}}' | head -3
