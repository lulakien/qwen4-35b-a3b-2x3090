#!/usr/bin/env bash
# one GPU, no model, ~20 GB of free RAM: patches/pleram/run_test.sh [-e GIB=2]
cd "$(dirname "$0")/../.." && . launch/image.env
M=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/common/ngram_embedding.py
exec flock /tmp/qwen4-gpu.lock timeout 200 docker run --rm --gpus '"device=0"' "$@" -v "$PWD/patches/pleram/ngram_embedding.py:$M:ro" \
  -v "$PWD/patches/pleram:/t:ro" --entrypoint python3 "$IMAGE" /t/test_pleram.py
