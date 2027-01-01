#!/usr/bin/env bash
# inside flock, one boot (~7 min): deadlock check with changing widths, step cost per width, thresholds tuned on session half 0, paired replay of the
# held-out half against fixed 7 in the same server, and the drafter's calibration under sampling (T=1).
# Re-run `job_tune.sh LABEL cost` after a change that makes verified rows cheaper: only the step costs and the new thresholds.
# usage: flock /tmp/qwen4-gpu.lock scripts/job_tune.sh [LABEL] [all|cost] ; env WIDTHS (policy, default 2,3,5,7), REC (recording), OV (overlay list)
cd "$(dirname "$0")/.."
trap 'launch/stop.sh >/dev/null 2>&1; exit 143' TERM INT   # `timeout` around this script must not leave a server behind
L=${1:-r7_dynk_tune}; export MODE=${2:-all} WIDTHS=${WIDTHS:-2,3,5,7} REC=${REC:-results/r7_dynk_rec/rec}
B="SPEC=dflash2 DRAFT_DIR=$HOME/ai/models/qwen4-35b-a3b-dflash2-dari MNBT=8192"
OV=${OV:-skinny86,hostar_ce,hostll,dflash2,draftw8,qsa86,w8dense,pov,gdn86,hcfuse,moefast}
mkdir -p "results/$L/ctl"; echo off > "results/$L/ctl/w"; rm -f results/$L/ctl/report.*
scripts/with_server.sh "$L" "$B OVERLAYS=$OV,specfield,dynk,dynkcheck VLLM_EXTRA=--enable-trace-replay EXTRA_ENV=-v,$PWD/results/$L/ctl:/dk,-e,QWEN4_DYNK_WIDTHS=2+3+4+5+6,-e,QWEN4_DYNK_THR=0.1:0.1:0.1:0.1:0.1,-e,QWEN4_DYNK_COEF=0.907:-0.329:-0.365:-0.379:-0.299:-0.300:-0.322:-0.215,-e,QWEN4_DYNK_CTL=/dk/w,-e,QWEN4_DYNK_CHECK=/dk/report" '
T=bench/agentloop/turns.json,bench/agentloop/turns2.json; ctl() { sleep 0.5; echo "$1" > $R/ctl/w; sleep 0.2; }
rp() { timeout ${4:-120} python3 bench/agent_loop.py replay --trace --streams $2 --temperature 0 --sessions $3 --turns $T --out $R/$1.json --label $1 | grep -E "WARN|$1" || { echo "FAILED or hung: $1"; exit 1; }; }
if [ $MODE = all ]; then
  ctl rc; rp check4 4 rq_replace,cache_bug,prose0,code1 60; rp check1 1 cache_bug_nothink 60; cat $R/ctl/report.0 | head -c 3000; echo
  ctl r; rp rand4 4 rq_replace,cache_bug,tests_new_nothink,prose2,code3 60; rp rand1 1 cache_bug 60
fi
timeout 200 python3 bench/step_cost.py $R/ctl/w $T --out $R/cost.json || exit 1
python3 bench/dynk_tune.py $REC $T $R/cost.json --widths $WIDTHS --all 2,3,4,5,6,7 --tune 0 --ctl $R/ctl/policy --coef 0.907:-0.329:-0.365:-0.379:-0.299:-0.300:-0.322:-0.215
if [ $MODE = all ]; then
  H=rq_replace,feature_patch,func_lines,review_prose,prose0,prose3,code0,code2
  HA=$H,rq_replace_nothink,review_prose_nothink,feature_patch_nothink,prose0_nothink,prose3_nothink,prose4,prose4_nothink,prose5,code0_nothink,code2_nothink,code3,code4
  ctl off; rp off1 1 $H; rp off4 4 $HA
  ctl "$(cat $R/ctl/policy)"; rp pol1 1 $H; rp pol4 4 $HA
  ctl "7 log=t1"; timeout 90 python3 bench/agent_loop.py replay --streams 4 --temperature 1 --sessions cache_bug,rewrite_async,gc_patch,prose1,prose2,code1,code5 --turns $T --out $R/t1.json --label t1 | head -1
  ctl off; python3 bench/filler.py >/dev/null 2>&1; ls -la $R/ctl
fi'
