#!/usr/bin/env bash
# Gates for overlay ckpt + PREFIX_UNIT=64 on any tree that has them in launch/{agent,general}.sh (merged build included).
# usage (INSIDE the GPU lock): scripts/warm_gates.sh PROFILE GATE LABEL      env passes through, so a switch is one assignment:
#   PROFILE agent|general   GATE resume|pool|loop|loop4|cap|boot
#   PREFIX_UNIT= ... base-sized hits     EXTRA_ENV="-e,QWEN4_STATE_PIN=0" ... one part off      DRY_RUN=1 ... print the server command
cd "$(dirname "$0")/.."; P=$1 G=$2 L=$3; BS=1152; [ "$P" = general ] && BS=1088
OV=$(grep -o 'OVERLAYS:-[^}]*' "launch/$P.sh" | cut -d- -f2-); R=results/$L; U=${PREFIX_UNIT-64}
case $G in
  resume) T=1; CMD="python3 bench/resume_check.py --bs $BS --cases 12 ${U:+--unit $U} --gaps $([ "$P$U" = agent ] && echo 1,600,2200 || echo 1,64,600) --out $R/r.json" ;;
  pool)   CMD="python3 bench/pool_check.py --out $R/r.json" ;;
  loop)   T=1; CMD="python3 bench/agent_loop.py replay --trace --temperature 0 --label $L --out $R/r.json" ;;
  loop4)  T=1; CMD="python3 bench/agent_loop.py replay --trace --temperature 0 --streams 4 --label $L --out $R/r.json" ;;
  cap)    CMD="python3 bench/cache_capacity.py --out $R/r.json" ;;
  boot)   CMD=true ;;
  *) echo "GATE resume|pool|loop|loop4|cap|boot"; exit 1 ;;
esac
[ -n "${T:-}" ] && export OVERLAYS="$OV,specfield" VLLM_EXTRA="${VLLM_EXTRA:+$VLLM_EXTRA,}--enable-trace-replay"
[ "${DRY_RUN:-0}" = 1 ] && { launch/$P.sh; echo "$CMD"; exit; }
mkdir -p "$R"; launch/stop.sh >/dev/null 2>&1; FORCE=1 launch/$P.sh > "$R/launch.txt" 2>&1 || { cat "$R/launch.txt"; exit 1; }
trap 'docker logs qwen4-w4a16 > "$R/server.log" 2>&1; launch/stop.sh >/dev/null' EXIT
ok=0; for _ in $(seq 1 100); do sleep 3; curl -sf localhost:8020/v1/models >/dev/null && { ok=1; break; }; docker ps -q -f name=qwen4-w4a16 | grep -q . || break; done
[ $ok = 1 ] || { echo "BOOT FAILED $L"; docker logs --tail 30 qwen4-w4a16; exit 1; }
docker logs qwen4-w4a16 2>&1 | grep -E "KV cache size|Disabling fine-grained" ; eval "$CMD" 2>&1 | tee "$R/r.txt"
