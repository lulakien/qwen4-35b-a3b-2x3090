#!/usr/bin/env bash
# Profile single-stream greedy decode (decode_ab's prose or code prompt, 128 forced tokens) with the torch profiler.
# usage: scripts/prof_decode.sh LABEL prose|code "ENV=... ENV=..."   (take /tmp/qwen4-gpu.lock around it)
# Trace -> results/profile/decode_<LABEL>_rank{0,1}.json.gz, summary -> .md (trace_summary.py), GPU events -> .tsv (trace_events.py).
set -eu
cd "$(dirname "$0")/.."
label=$1; kind=$2; envs=$3
CD=${CACHE_DIR:-$HOME/.cache/qwen4-w4a16}
docker run --rm -v "$CD":/c alpine rm -rf /c/prof_tmp
launch/stop.sh >/dev/null 2>&1 || true
env FORCE=1 $envs VLLM_EXTRA=--profiler-config.profiler=torch,--profiler-config.torch_profiler_dir=/root/.cache/prof_tmp launch/serve.sh > /dev/null
for i in $(seq 1 120); do curl -sf localhost:8020/v1/models >/dev/null && break; sleep 5; done
KIND=$kind python3 - <<'PY'
import json, os, sys, urllib.request
sys.path.insert(0, "bench")
import decode_ab as D
p = D.PROMPTS[os.environ["KIND"]]
def post(path, body=None):
    r = urllib.request.Request("http://127.0.0.1:8020"+path, data=json.dumps(body or {}).encode(), headers={"Content-Type":"application/json"})
    return urllib.request.urlopen(r, timeout=600).read()
m = json.loads(urllib.request.urlopen("http://127.0.0.1:8020/v1/models").read())["data"][0]["id"]
body = lambda n: {"model": m, "messages": [{"role": "user", "content": f"[{n}] " + p}], "max_tokens": 128,
                  "min_tokens": 128, "ignore_eos": True, "temperature": 0,
                  "chat_template_kwargs": {"enable_thinking": False}}
post("/v1/chat/completions", body("warm"))
post("/start_profile")
post("/v1/chat/completions", body("prof"))
post("/stop_profile")
PY
sleep 20
launch/stop.sh >/dev/null 2>&1 || true
for r in 0 1; do
  f=$(ls -t "$CD"/prof_tmp/*rank$r*.json.gz "$CD"/prof_tmp/*/*rank$r*.json.gz 2>/dev/null | head -1 || true)
  [ -n "$f" ] || { echo "no rank$r trace in $CD/prof_tmp"; ls -R "$CD/prof_tmp" | head; exit 1; }
  o="results/profile/decode_${label}_rank$r"
  cp "$f" "$o.json.gz"
  python3 scripts/trace_summary.py "$o.json.gz" > "$o.md"
  python3 scripts/trace_events.py "$o.json.gz" "$o.tsv"
  head -3 "$o.md"
done
