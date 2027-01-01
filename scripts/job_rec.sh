#!/usr/bin/env bash
# inside flock: record drafts + selector scores at every output position of the recorded turns
cd "$(dirname "$0")/.."
B="SPEC=dflash2 DRAFT_DIR=$HOME/ai/models/qwen4-35b-a3b-dflash2-dari MNBT=8192"
O="OVERLAYS=skinny86,hostar_ce,hostll,dflash2,draftw8,qsa86,w8dense,pov,gdn86,hcfuse,moefast"
L=${1:-r7_dynk_rec}; mkdir -p "results/$L/rec"
scripts/with_server.sh "$L" "$B $O,confrec VLLM_EXTRA=--enable-trace-replay EXTRA_ENV=-v,$PWD/results/$L/rec:/dk,-e,QWEN4_CONFREC=/dk" \
  'python3 bench/agent_loop.py replay --trace --streams 8 --temperature 0 --turns bench/agentloop/turns.json,bench/agentloop/turns2.json --out $R/all.json --label rec; python3 bench/filler.py; ls -la $R/rec | tail -3'
