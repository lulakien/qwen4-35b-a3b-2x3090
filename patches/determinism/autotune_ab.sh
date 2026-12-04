#!/usr/bin/env bash
# Cross-process A/B of the prefill numerics: two fresh processes, same inputs.
#
# Triton's autotuner picks its config by timing at first call (FLA's chunk
# kernels autotune BG/BK/num_warps at startup), so two server starts can pick
# different configs -- and chunk_o's BK changes the fp32 accumulation order.
# This script dumps the op outputs of two independent processes and compares
# them bitwise.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=vllm/vllm-openai:qwen4
GROUP=${GROUP:-gdn}
GPU=${GPU:-1}
LOCK=${LOCK:-/tmp/qwen4-gpu.lock}
TCDIR=${TCDIR:-/tmp/tc-det}
rm -rf "$HERE/results/abA" "$HERE/results/abB"

for t in A B; do
  flock -w 1200 "$LOCK" timeout 420 docker run --rm \
    --gpus "\"device=$GPU\"" \
    -v "$HERE:/det" -v "$TCDIR:/tc" \
    -e TRITON_CACHE_DIR=/tc -e PYTHONUNBUFFERED=1 \
    --entrypoint python3 "$IMAGE" /det/test_ops.py \
      --groups "$GROUP" --iters 2 --dump "/det/results/ab$t" \
    | grep -v USDT | tail -20
  echo "=== dump $t rc=$?"
done

docker run --rm -v "$HERE:/det" --entrypoint python3 "$IMAGE" \
  /det/compare_dumps.py /det/results/abA /det/results/abB
