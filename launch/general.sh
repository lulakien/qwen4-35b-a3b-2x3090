#!/usr/bin/env bash
# Profile "general": MTP=2 + all sm_86 overlays. Best for mixed chat/prose/tool use; 262K context, ~600K-token KV pool.
# w8dense = int8 per-channel dense projections (+15% decode, NLL unchanged, top-1 agreement 98.2% vs 98.6% A/A);
# for BF16-exact dense weights pass OVERLAYS without it (see REPORT.md).
# pov = prefill all-reduce overlap (+8-9% cold prefill; must come after hostar_ce, and after dflash2 if used).
# Any launch/serve.sh env var can still be overridden, e.g. MAXLEN=131072 launch/general.sh
# ckpt + PREFIX_UNIT=64 = follow-up turns resume at the previous prompt's end, not at the last KV block (PREFIX_UNIT= turns it off).
HERE=$(cd "$(dirname "$0")" && pwd)
export MTP=${MTP:-2} LOCAL_ARGMAX=${LOCAL_ARGMAX:-1} MNBT=${MNBT:-8192} PREFIX_UNIT=${PREFIX_UNIT-64} OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,hostll,draftw8,qsa86,w8dense,pov,headscreen,gdn86,hcfuse,moefast,inprep,pleram,ckpt}
exec "$HERE/serve.sh" "$@"
