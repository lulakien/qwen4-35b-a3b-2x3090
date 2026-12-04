#!/usr/bin/env bash
# Capture real QSA prefill inputs (rank 0) from one long eager prefill.
# Holds the GPU lock for the whole run; uses launch/serve.sh (RAM/other-server guards) and launch/stop.sh.
# usage: patches/qsamr/capture/run_capture.sh [chars=260000]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
DUMP="$HERE/dumps"; mkdir -p "$DUMP"
python3 "$HERE/make_capture.py"
export NAME=qwen4-qsamr-cap PORT=8031 OVERLAYS=qsamr/capture MTP=0 MNBT=8192 MAXSEQS=1
export EXTRA_ENV="-v $DUMP:/dump -e QWEN4_QSAMR_DUMP=/dump -e QWEN4_QSAMR_DUMP_LAYERS=${LAYERS:-1,8}"
exec flock /tmp/qwen4-gpu.lock bash -c '
  set -e
  "'"$ROOT"'/launch/serve.sh" --enforce-eager
  trap "NAME=$NAME \"'"$ROOT"'/launch/stop.sh\" >/dev/null 2>&1 || true" EXIT
  for i in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    docker ps -q -f name="^$NAME$" | grep -q . || { echo "server died"; docker logs --tail 50 $NAME; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy"; exit 1; }
  python3 "'"$HERE"'/client.py" "http://127.0.0.1:$PORT" "${1:-260000}"
  docker logs $NAME 2>&1 | grep -c "qsamr capture" || true
' bash "$@"
