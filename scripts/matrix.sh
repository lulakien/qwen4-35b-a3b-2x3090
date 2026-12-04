#!/usr/bin/env bash
# Boot each server config in turn and run a reduced suite (decode_ab, agent_stream short/16k/64k, nll,
# toolcall parity) into results/<label>/. Each line of the matrix: "<label> <env assignments...>".
# usage: scripts/matrix.sh MATRIX_FILE   (the matrices used for REPORT.md are in experiments/matrices/)
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
while read -r label envs; do
  [ -z "$label" ] || [ "${label:0:1}" = "#" ] && continue
  R=results/$label; mkdir -p "$R"
  echo "=== $label ($envs) $(date +%T)"
  launch/stop.sh >/dev/null 2>&1
  env FORCE=1 $envs launch/serve.sh > "$R/launch.txt" 2>&1
  ok=0
  for i in $(seq 1 120); do
    sleep 5
    curl -sf localhost:8020/v1/models >/dev/null && { ok=1; break; }
    docker ps -q -f name=qwen4-w4a16 | grep -q . || break
  done
  docker logs qwen4-w4a16 > "$R/server.log" 2>&1
  if [ $ok != 1 ]; then echo "  BOOT FAILED (see $R/server.log)"; continue; fi
  grep -E "GPU KV cache size|Available KV cache memory|Model loading took" "$R/server.log" | head -4 > "$R/kv.txt"
  echo "$envs" > "$R/config.env"
  python3 bench/decode_ab.py --label "$label" --out "$R/decode_ab.json" > "$R/decode_ab.log" 2>&1 || echo "  decode_ab failed"
  python3 bench/agent_stream.py --contexts "${CONTEXTS:-short,16k,64k}" --label "$label" --out "$R/agent_stream.json" > "$R/agent_stream.log" 2>&1 || echo "  agent_stream failed"
  python3 bench/nll.py --out "$R/nll.json" > "$R/nll.log" 2>&1 || echo "  nll failed"
  python3 bench/toolcall_parity.py --out "$R/toolcall_parity.json" > "$R/toolcall.log" 2>&1 || echo "  toolcall parity FAIL"
  if [ "${DETCHECK:-0}" = 1 ]; then
    python3 bench/det_check.py --out "$R/det_check.json" > "$R/det_check.log" 2>&1 || echo "  det_check failed"
    tail -1 "$R/det_check.log"
  fi
  docker logs qwen4-w4a16 > "$R/server.log" 2>&1
  python3 bench/summarize.py "$R" > "$R/summary.md" 2>/dev/null
  echo "  done $(date +%T)"
done < "$1"
