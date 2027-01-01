#!/usr/bin/env bash
# usage (inside flock): scripts/with_server.sh LABEL "ENV ASSIGNMENTS" 'command'   boot, run, stop
cd "$(dirname "$0")/.."; R=results/$1; mkdir -p "$R"
launch/stop.sh >/dev/null 2>&1
env FORCE=1 $2 launch/serve.sh > "$R/launch.txt" 2>&1 || { cat "$R/launch.txt"; exit 1; }
ok=0
for i in $(seq 1 100); do sleep 3; curl -sf localhost:8020/v1/models >/dev/null && { ok=1; break; }; docker ps -q -f name=qwen4-w4a16 | grep -q . || break; done
docker logs qwen4-w4a16 > "$R/server.log" 2>&1
[ $ok = 1 ] || { echo "BOOT FAILED $1"; tail -30 "$R/server.log"; launch/stop.sh; exit 1; }
echo "$2" > "$R/config.env"; grep -E "GPU KV cache size" "$R/server.log" | tail -1
R=$R bash -c "$3"
docker logs qwen4-w4a16 > "$R/server.log" 2>&1
launch/stop.sh >/dev/null
