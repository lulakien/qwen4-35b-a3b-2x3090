#!/usr/bin/env bash
# Prefill-only A/B: boot each matrix line ("<label> <env...>") and measure cold TTFT; LP=1 also compares long-prompt logprobs.
# usage: [CTX=16k,64k] [REPS=3] [LP=1] flock /tmp/qwen4-gpu.lock scripts/pf_ab.sh MATRIX
set -u
cd "$(dirname "$0")/.."
REF=${REF:-$HOME/ai/qwen4-35b-3090/results/split_quality/ref_long_det.json}
while read -r label envs; do
  [ -z "$label" ] || [ "${label:0:1}" = "#" ] && continue
  R=results/$label; mkdir -p "$R"
  launch/stop.sh >/dev/null 2>&1
  for i in $(seq 1 60); do docker ps -q --filter "ancestor=$(. launch/image.env; echo $IMAGE)" | grep -q . || break; sleep 2; done  # stray microbenchmarks
  env FORCE=1 $envs launch/serve.sh > "$R/launch.txt" 2>&1
  for i in $(seq 1 100); do sleep 2; curl -sf localhost:8020/v1/models >/dev/null && break; docker ps -q -f name=qwen4-w4a16 | grep -q . || break; done
  [ "${CTX:-}" = none ] || python3 bench/agent_stream.py --contexts "${CTX:-16k,64k}" --reps "${REPS:-3}" --max-tokens 8 --label "$label" --out "$R/pf.json" > "$R/pf.log" 2>&1 || echo "$label FAILED"
  [ "${LP:-0}" = 1 ] && python3 bench/logprob_ref.py compare --ref "$REF" --long 80000 --out "$R/lp_long.json" > "$R/lp.log" 2>&1 && tail -3 "$R/lp.log"
  [ "${DEC:-0}" = 1 ] && python3 bench/decode_ab.py --label "$label" --out "$R/decode_ab.json" > "$R/decode_ab.log" 2>&1
  docker logs qwen4-w4a16 > "$R/server.log" 2>&1
  echo "$envs" > "$R/config.env"
  echo "== $label"; [ "${CTX:-}" = none ] || python3 scripts/pf_show.py "$R/pf.json"
done < "$1"
launch/stop.sh >/dev/null 2>&1
