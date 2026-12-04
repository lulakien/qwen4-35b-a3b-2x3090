#!/usr/bin/env bash
# Profile "general": MTP=2 + all sm_86 overlays. Best for mixed chat/prose/tool use; 262K context, ~505K-token KV pool.
# w8dense = int8 per-channel dense projections (+15% decode, NLL unchanged, top-1 agreement 98.2% vs 98.6% A/A);
# for BF16-exact dense weights pass OVERLAYS without it (see REPORT.md).
# Any launch/serve.sh env var can still be overridden, e.g. MAXLEN=131072 launch/general.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export MTP=${MTP:-2} MNBT=${MNBT:-8192} OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,draftw8,qsa86,w8dense}
exec "$HERE/serve.sh" "$@"
