#!/usr/bin/env bash
# run a patches/gdn86 test with the overlay's files mounted (no lock taken here): [NS=1] scripts/run_gdn_test.sh /k/test_x.py args
cd "$(dirname "$0")/.."; . launch/image.env
S=$(realpath ../merged/patches/skinny86); GL=$(realpath "${GL:-patches/gdn86/gdn_lazy.py}")  # GL: another gdn_lazy.py (e.g. the one merged with l2pf)
F=$(realpath "${FILES:-patches/gdn86}")  # FILES: folder of the other gdn86 files
P=/usr/local/lib/python3.14/dist-packages/vllm; O=$PWD/patches/gdn86; mkdir -p .tc
exec timeout ${T:-400} docker run --rm --gpus '"device='${GPU:-1}'"' -e PYTHONDONTWRITEBYTECODE=1 -e QWEN4_GDN_LAZY=1 -e QWEN4_GDN86=1 \
 -e QWEN4_GDN_NOSCRATCH=${NS:-1} -e TRITON_CACHE_DIR=/tc -v $PWD/.tc:/tc -v $O:/k \
 -v $GL:$P/model_executor/layers/mamba/gdn/gdn_lazy.py:ro -v $S:/skinny86:ro -e QWEN4_L2PF=${L2PF-gate:1+gdnout:2} -e CTRL=${CTRL:-0} -e INPLACE=${INPLACE:-0} -v $F/mamba_utils.py:$P/v1/worker/mamba_utils.py:ro \
 -v $F/qwen_gdn_linear_attn.py:$P/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro -v $F/mamba_hybrid.py:$P/v1/worker/gpu/model_states/mamba_hybrid.py:ro --entrypoint python3 $IMAGE "$@"
