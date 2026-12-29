#!/usr/bin/env bash
# run a two-GPU standalone test from this copy under the GPU lock: gpu_test.sh PATCH_DIR SCRIPT [docker -e args...]
cd "$(dirname "$0")/.."; source launch/image.env; D=$1; S=$2; shift 2
exec flock /tmp/qwen4-gpu.lock timeout 280 docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g -e NCCL_P2P_DISABLE=1 \
  -e NCCL_CUMEM_ENABLE=0 -e HOSTAR_BUILD_DIR=/root/.cache/hostar-test-build -v $HOME/.cache/qwen4-w4a16:/root/.cache "$@" -v $PWD/patches/$D:/hostar:ro \
  --entrypoint python3 $IMAGE /hostar/$S
