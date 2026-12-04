#!/usr/bin/env bash
# usage: dev/run.sh script.py [args]  -- runs in the pinned image on GPU 1 with the qsamr overlay mounted
HERE=$(cd "$(dirname "$0")/.." && pwd); source "$HERE/../../launch/image.env"
exec flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=1"' --ipc=host \
  -v "$HERE":/k -v "$HERE/../qsa86":/k86:ro \
  -v "$HERE/qsa.py":/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py:ro \
  -v "$HOME/.cache/qsamr-triton":/root/.triton \
  -e QWEN4_QSA86=1 ${QSAMR_ENV:-} --entrypoint python3 "$IMAGE" "$@"
