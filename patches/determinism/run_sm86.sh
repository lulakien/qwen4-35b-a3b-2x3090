#!/usr/bin/env bash
# Run the op-level determinism probe on GPU1 under the shared GPU lock.
#
#   ./run_sm86.sh            # all batches
#   ./run_sm86.sh gdn qsa    # selected groups (one docker run per group)
#
# Each batch is a separate `docker run` so no single GPU job runs long:
# the Triton groups pay kernel-compile + autotune time on their first call.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
IMAGE=vllm/vllm-openai:qwen4
GPU=${GPU:-1}
LOCK=${LOCK:-/tmp/qwen4-gpu.lock}
ITERS=${ITERS:-20}
OUT=${OUT:-$HERE/results}
TCDIR=${TCDIR:-/tmp/tc-det}
mkdir -p "$OUT" "$TCDIR"

if [ $# -gt 0 ]; then BATCHES="$*"; else BATCHES="moe dense gdn qsa ple sampler shape"; fi
for g in $BATCHES; do
  echo "=== group $g $(date +%H:%M:%S)"
  flock -w 1200 "$LOCK" timeout 420 docker run --rm \
    --gpus "\"device=$GPU\"" \
    -v "$HERE:/det" -v "$TCDIR:/tc" \
    -e TRITON_CACHE_DIR=/tc -e PYTHONUNBUFFERED=1 \
    --entrypoint python3 "$IMAGE" /det/test_ops.py \
      --groups "$g" --iters "$ITERS" --jsonl "/det/results/${g}.jsonl"
  rc=$?
  echo "=== group $g rc=$rc"
  if [ $rc -ne 0 ]; then echo "batch $g FAILED"; fi
done
