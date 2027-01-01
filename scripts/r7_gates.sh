#!/usr/bin/env bash
# one boot + a list of checks. usage (inside the GPU lock): r7_gates.sh PROFILE LABEL [trace] -- "cmd1" "cmd2" ...   ($R = results/LABEL)
cd "$(dirname "$0")/.."; P=$1 L=$2; shift 2; R=results/$L; mkdir -p "$R"
if [ "$1" = trace ]; then shift; OV=$(grep -o 'OVERLAYS:-[^}]*' "launch/$P.sh" | cut -d- -f2-); export OVERLAYS="$OV,specfield" VLLM_EXTRA="${VLLM_EXTRA:+$VLLM_EXTRA,}--enable-trace-replay"; fi
shift; launch/stop.sh >/dev/null 2>&1; FORCE=1 launch/$P.sh > "$R/launch.txt" 2>&1 || { cat "$R/launch.txt"; exit 1; }
trap 'docker logs qwen4-w4a16 > "$R/server.log" 2>&1; launch/stop.sh >/dev/null' EXIT
ok=0; for _ in $(seq 1 120); do sleep 3; curl -sf localhost:8020/v1/models >/dev/null && { ok=1; break; }; docker ps -q -f name=qwen4-w4a16 | grep -q . || break; done
[ $ok = 1 ] || { echo "BOOT FAILED $L"; docker logs --tail 40 qwen4-w4a16; exit 1; }
docker logs qwen4-w4a16 2>&1 | grep -E "KV cache size"
for c in "$@"; do echo "== $(date +%T) $c"; (eval "$c") 2>&1 | tee -a "$R/out.txt"; echo "   exit ${PIPESTATUS[0]}"; done
