#!/usr/bin/env bash
# Profile "agent": DFlash2 drafter (2-7 drafts verified per step, overlay dynk) + all sm_86 overlays. Best for coding agents
# (~620 tok/s on code, single stream); prose is ~10% slower than launch/general.sh.
# w8dense = int8 per-channel dense projections (+15% decode, NLL unchanged, top-1 agreement 98.2% vs 98.6% A/A);
# for BF16-exact dense weights pass OVERLAYS without it (see REPORT.md).
# pov = prefill all-reduce overlap (+8-9% cold prefill; must come after hostar_ce and dflash2).
# ckpt + PREFIX_UNIT=64 = follow-up turns resume at the previous prompt's end, not at the last KV block (PREFIX_UNIT= turns it off).
HERE=$(cd "$(dirname "$0")" && pwd)
# Drafter: dari-ai's coding-agent fine-tune of RadixArk's DFlash2 when it is on disk (same architecture; +38-50% accepted
# tokens on tool calls and non-thinking agent turns, same on plain code/prose), else RadixArk's original.
M=$HOME/ai/models
[ -n "${DRAFT_DIR:-}" ] || { DRAFT_DIR=$M/qwen4-35b-a3b-dflash2-dari; [ -f "$DRAFT_DIR/model.safetensors" ] || DRAFT_DIR=$M/qwen4-35b-a3b-dflash2; }
export DRAFT_DIR
export SPEC=${SPEC:-dflash2} MNBT=${MNBT:-8192} PREFIX_UNIT=${PREFIX_UNIT-64} OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,hostll,dflash2,draftw8,qsa86,w8dense,pov,headscreen,gdn86,hcfuse,moefast,inprep,pleram,ckpt,dynk}
exec "$HERE/serve.sh" "$@"
