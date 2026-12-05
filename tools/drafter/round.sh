#!/usr/bin/env bash
# One DFlash2 fine-tune round end to end (notes/drafter-finetune-runbook.md has every step by hand).
# Holds /tmp/qwen4-gpu.lock for the whole run, like scripts/spec_al_suite.sh, with the same host-memory watchdog.
#
#   ROUND=1 tools/drafter/round.sh                     # all phases
#   ROUND=1 PHASES=train,export,eval tools/drafter/round.sh   # resume from a phase (each phase is re-runnable)
#   DRY_RUN=1 ROUND=1 tools/drafter/round.sh           # print the commands only (no lock, no GPU)
#
# env (defaults): ROUND [1]  PHASES [gen,dump,build,train,export,eval]
#   TOKEN_BUDGET [2500000]  positions (prompt+completion tokens) generated this round = ~51 GB of taps; size it
#                            to free disk: (free GB - 25) * 1e9 / 20500  (the study's 3.9M needs ~105 GB free)
#   EVAL_N [96]             held-out samples dumped for the trainer's eval loss (~2.6 GB)
#   GEN_CONC [8]  DUMP_CONC [2]  MAX_LEN [8192]  NPROC [2] (trainer GPUs; 1 = single-GPU plan)
#   INIT [round 1: ~/ai/data/drafter/ckpt/qwen4-dflash2-canonical; round N: ckpt/r<N-1>-canonical]
#   BASELINE [1]  also measure the unmodified drafter in the eval phase (skipped when its files exist)
#   TRAIN_ARGS []   extra SpecForge overrides for the train phase (e.g. training.attention_backend=sdpa)
set -uo pipefail
cd "$(dirname "$0")/../.."
R=${ROUND:-1}
PHASES=",${PHASES:-gen,dump,build,train,export,eval},"
D=$HOME/ai/data/drafter
PY=$HOME/ai/drafter-env/.venv/bin/python
SF=$HOME/ai/drafter-env/.venv/bin/specforge
CFG=tools/drafter/configs/qwen4-w4a16-dflash2-ft.yaml
RUN_ID=qwen4-dflash2-ft-r$R
RUN_DIR=$D/runs/$RUN_ID
EXPORT=$HOME/ai/models/qwen4-dflash2-ft-r$R
OUT=results/drafter_ft/round$R
NPROC=${NPROC:-2}
if [ "$R" -gt 1 ]; then INIT=${INIT:-$D/ckpt/r$((R - 1))-canonical}; else INIT=${INIT:-$D/ckpt/qwen4-dflash2-canonical}; fi
SKIP=(); for ((i = 1; i < R; i++)); do SKIP+=(--skip-from "$D/gen/round$i.jsonl"); done
DRY=${DRY_RUN:-0}

run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
has() { [[ "$PHASES" == *",$1,"* ]]; }
stamp() { local m; m="$(date +%F' '%T) $*"; echo "$m"; [ "$DRY" = 1 ] || echo "$m" >> "$OUT/phases.log"; }
LOGSINK() { if [ "$DRY" = 1 ]; then echo /dev/null; else echo "$OUT/$1"; fi; }  # dry runs write nothing
[ "$DRY" = 1 ] || mkdir -p "$OUT" "$D/gen" "$D/taps" "$D/ds" "$D/runs" "$D/ckpt"

if [ "$DRY" != 1 ]; then
  exec 9>/tmp/qwen4-gpu.lock; flock 9
  watch_mem() {  # same policy as scripts/spec_al_suite.sh
    local min_kib=$(( ${WATCH_MIN_GIB:-3} * 1048576 ))
    while sleep 2; do
      local avail; avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
      if [ "$avail" -lt "$min_kib" ]; then
        echo "$(date +%T) MemAvailable ${avail} KiB < limit: stopping server" >> "$OUT/memwatch.log"
        launch/stop.sh >/dev/null 2>&1
      fi
    done
  }
  watch_mem & WATCH=$!
  trap 'kill $WATCH 2>/dev/null; rm -f "$D/tapdump/ARMED"; launch/stop.sh >/dev/null 2>&1' EXIT
fi

boot() {  # boot <log name> <launcher> [env...]: (re)start the server and wait for /v1/models
  local log=$1 launcher=$2; shift 2
  run launch/stop.sh
  if [ "$DRY" = 1 ]; then echo "+ env FORCE=1 $* $launcher"; return 0; fi
  env FORCE=1 "$@" "$launcher" > "$OUT/launch_$log.txt" 2>&1 || { stamp "launch $log failed"; return 1; }
  for _ in $(seq 1 180); do sleep 5; curl -sf localhost:8020/v1/models >/dev/null && return 0; done
  stamp "server $log not ready"; return 1
}

set -e
if has gen || has dump; then
  stamp "round $R: boot agent profile + tapdump overlay"
  boot tapdump tools/drafter/serve_tapdump.sh
fi
if has gen; then
  stamp "gen: train prompts, budget ${TOKEN_BUDGET:-2500000} positions"
  run python3 tools/drafter/gen_data.py --prompts "$D/prompts/train.jsonl" --out "$D/gen/round$R.jsonl" \
      --concurrency "${GEN_CONC:-8}" --token-budget "${TOKEN_BUDGET:-2500000}" "${SKIP[@]}"
  stamp "gen: held-out prompts (once; resumable)"
  run python3 tools/drafter/gen_data.py --prompts "$D/prompts/eval.jsonl" --out "$D/gen/eval.jsonl" \
      --concurrency "${GEN_CONC:-8}" --limit "${EVAL_N:-96}"
fi
if has dump; then
  stamp "dump: taps for round $R"
  run "$PY" tools/drafter/dump_taps.py --gen "$D/gen/round$R.jsonl" --out "$D/taps/round$R/train" \
      --max-len "${MAX_LEN:-8192}" --concurrency "${DUMP_CONC:-2}"
  run "$PY" tools/drafter/dump_taps.py --gen "$D/gen/eval.jsonl" --out "$D/taps/round$R/eval" \
      --max-len "${MAX_LEN:-8192}" --concurrency "${DUMP_CONC:-2}" --limit "${EVAL_N:-96}"
  run launch/stop.sh
fi
if has build; then
  stamp "build: SpecForge offline features (deletes the dumps as it goes)"
  run "$PY" tools/drafter/build_dataset.py --taps "$D/taps/round$R/train" --out "$D/ds/round$R/train" \
      --max-len "${MAX_LEN:-8192}" --delete-src
  run "$PY" tools/drafter/build_dataset.py --taps "$D/taps/round$R/eval" --out "$D/ds/round$R/eval" \
      --max-len "${MAX_LEN:-8192}" --delete-src
fi
if has train; then
  ACC=$((16 / NPROC))
  # SpecForge refuses a plan whose last optimizer step has an incomplete accumulation: cap the run at whole steps
  # (drops < NPROC*ACC samples). First GPU run: 1,124 samples / 2 ranks = 562 micro-batches, not divisible by 8.
  NTRAIN=$(find "$D/ds/round$R/train" -name '*.ckpt' 2>/dev/null | wc -l)
  STEPS=$((NTRAIN / (NPROC * ACC)))
  stamp "train: $RUN_ID from $INIT on $NPROC GPU(s), $NTRAIN samples -> $STEPS optimizer steps"
  run launch/stop.sh
  run env NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 "$SF" train -c "$CFG" \
      run_id="$RUN_ID" output_dir="$RUN_DIR" initialization.checkpoint="$INIT" \
      data.hidden_states_path="$D/ds/round$R/train" data.eval_hidden_states_path="$D/ds/round$R/eval" \
      deployment.trainer.nproc_per_node="$NPROC" training.accumulation_steps=$ACC training.max_steps=$STEPS \
      ${TRAIN_ARGS:-} 2>&1 | tee "$(LOGSINK train.log)"
  [ "$DRY" = 1 ] || [ -d "$RUN_DIR/$RUN_ID-latest" ] || { stamp "train failed (no $RUN_DIR/$RUN_ID-latest); stopping"; exit 1; }
fi
if has export; then
  stamp "export: $RUN_DIR/$RUN_ID-latest -> $EXPORT (+ canonical copy for round $((R + 1)))"
  run rm -rf "$EXPORT" "$D/ckpt/r$R-canonical"
  run "$PY" tools/drafter/convert_dflash2.py export --ckpt "$RUN_DIR/$RUN_ID-latest" --out "$EXPORT"
  run "$PY" tools/drafter/convert_dflash2.py import --src "$EXPORT" --out "$D/ckpt/r$R-canonical"
fi
if has eval; then
  evals() {  # evals <label>: the three measurements against the running server
    local l=$1
    run python3 bench/spec_al_bench.py --n 40 --concurrency 8 --out "$OUT/spec_al_${l}_think.json"
    run python3 bench/spec_al_bench.py --n 40 --concurrency 8 --no-thinking --out "$OUT/spec_al_${l}_nothink.json"
    run python3 bench/decode_ab.py --label "$l" --reps 5 --out "$OUT/decode_ab_${l}.json"
    run python3 tools/drafter/eval_al.py --n 24 --thinking both --out "$OUT/eval_al_${l}.json"
  }
  if [ "${BASELINE:-1}" = 1 ] && [ ! -f "results/drafter_ft/baseline/eval_al_base.json" ]; then
    stamp "eval: baseline drafter"
    OUT_SAVE=$OUT; OUT=results/drafter_ft/baseline; [ "$DRY" = 1 ] || mkdir -p "$OUT"
    boot base launch/agent.sh
    evals base
    OUT=$OUT_SAVE
  fi
  stamp "eval: round $R drafter ($EXPORT)"
  boot ft launch/agent.sh DRAFT_DIR="$EXPORT"
  evals "ft_r$R"
  run launch/stop.sh
fi
stamp "round $R done: compare $OUT/*_ft_r$R.json with results/drafter_ft/baseline/*_base.json"
echo "disk: when the round is judged, free it with
  rm -rf $D/ds/round$R $D/taps/round$R            # ~51 GB of features (regenerable from $D/gen/round$R.jsonl)
  rm -rf $RUN_DIR                                 # training_state.pt incl. optimizer (~4 GB); $EXPORT stays"
