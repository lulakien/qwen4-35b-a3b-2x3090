#!/usr/bin/env bash
# Qwen4-35B-A3B, our W4A16 build (INT4 routed experts from Qwen's BF16 + Qwen's FP8 n-gram table), 2x RTX 3090,
# TP2 over PCIe (PHB, no NVLink). Separate from every Inkling container/port/cache.
#
# usage: launch/serve.sh [extra vLLM flags]
# env (defaults in brackets):
#   NAME [qwen4-w4a16]  PORT [8020]  GPUS [0,1]  TP [2]
#   MTP [1]          draft tokens for the built-in MTP head; 0 = off
#   KV [auto]        auto = BF16 KV; fp8 = --kv-cache-dtype fp8 (Triton QSA path byte-decodes fp8 in software on sm_86)
#   DET [0]          1 = append overlays detalign + determinism: identical requests give bit-identical outputs
#                    (batch 1, no prefix-cache hit); ~free with moefast in OVERLAYS (+0.03 ms/step), 2-5% without
#   LOCAL_ARGMAX [0] 1 = MTP drafts take a vocab-parallel argmax (needs draftw8; no full draft-logit gather)
#   DRAFT_HEAD []    fp8 = MTP draft uses an FP8 weight-only copy of lm_head (target head unchanged)
#   SPEC [mtp]       mtp = built-in MTP head (MTP tokens); dflash2 = RadixArk DFlash2 drafter, k=7 (needs OVERLAYS
#                    to include dflash2; drafter at DRAFT_DIR [~/ai/models/qwen4-35b-a3b-dflash2])
#   ENGRAM [ram]     ram = n-gram table in pinned host RAM (vLLM default; ~28 GiB per server with overlay pleram, ~42 without)
#                    disk = --engram-config.disk_offload true: ~9 GiB per server, 5-9% slower on agent turns
#   MAXLEN [262144]  UTIL [0.94]  MAXSEQS [8]
#   TEXT_ONLY [1]    1 = --language-model-only (skip the vision tower; frees VRAM)
#   MNBT []          --max-num-batched-tokens (prefill chunk; vLLM picks 2048 with spec decode)
#   PREFIX_UNIT []  --prefix-match-unit: prefix-cache hits may end every N tokens instead of every KV block
#                    (use 64; the agent profile also needs overlay ckpt; unset = block-sized hits)
#   CG_MAX []        --compilation-config max_cudagraph_capture_size (unset = vLLM default)
#   OVERLAYS []      comma- or space-separated opt-in patch names under patches/ (each patches/<name>/mounts.txt lists
#                    "<file in patches/<name>> <absolute path in the image>" lines; mounted read-only; when two
#                    overlays mount the same path, the later one in OVERLAYS wins)
#   EXTRA_ENV []     extra "-e K=V" docker args (space or comma separated)
#   MODEL_DIR [~/ai/models/qwen4-35b-a3b-w4a16-fp8ple]   FORCE=1 skips the busy-GPU check
#   DRY_RUN=1        print the docker command only
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/launch/image.env"
NAME=${NAME:-qwen4-w4a16}
PORT=${PORT:-8020}
GPUS=${GPUS:-0,1}
TP=${TP:-2}
MODEL_DIR=${MODEL_DIR:-$HOME/ai/models/qwen4-35b-a3b-w4a16-fp8ple}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/qwen4-w4a16}
mkdir -p "$CACHE_DIR"

ARGS=(--served-model-name qwen4-35b-a3b-w4a16 --trust-remote-code
      --tensor-parallel-size "$TP" --disable-custom-all-reduce
      --max-model-len "${MAXLEN:-262144}" --gpu-memory-utilization "${UTIL:-0.94}" --max-num-seqs "${MAXSEQS:-8}"
      --enable-prefix-caching --enable-prompt-tokens-details
      --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
[ "${TEXT_ONLY:-1}" = 1 ] && ARGS+=(--language-model-only) || ARGS+=(--limit-mm-per-prompt '{"image":4,"video":0}')
case "${KV:-auto}" in auto) ;; fp8) ARGS+=(--kv-cache-dtype fp8) ;; *) echo "KV=auto|fp8"; exit 1 ;; esac
case "${ENGRAM:-ram}" in ram) ;; disk) ARGS+=(--engram-config.disk_offload true) ;; *) echo "ENGRAM=ram|disk"; exit 1 ;; esac
MTP=${MTP:-1}
OVERLAYS="${OVERLAYS:-}"; OVERLAYS="${OVERLAYS//,/ }"   # comma or space separated
[ "${DET:-0}" = 1 ] && OVERLAYS="$OVERLAYS detalign determinism"   # batch-1 bitwise-repeatable outputs
EXTRA_MOUNTS=()
case "${SPEC:-mtp}" in
  mtp) DH=""; [ -n "${DRAFT_HEAD:-}" ] && DH=",\"draft_lm_head_quantization\":\"$DRAFT_HEAD\""
       [ "${LOCAL_ARGMAX:-0}" = 1 ] && DH="$DH,\"use_local_argmax_reduction\":true"
       [ "$MTP" != 0 ] && ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true$DH}") ;;
  dflash2)
    [[ " ${OVERLAYS:-} " == *" dflash2 "* ]] || { echo "SPEC=dflash2 needs OVERLAYS to include dflash2"; exit 1; }
    DKV=""; [ "${KV:-auto}" = fp8 ] && { DKV=',"kv_cache_dtype":"bfloat16"'; ARGS+=(--block-size 2304); }
    # vLLM picks the DFlash speculator only when the drafter path contains "dflash"
    EXTRA_MOUNTS=(-v "${DRAFT_DIR:-$HOME/ai/models/qwen4-35b-a3b-dflash2}:/models/qwen4-dflash2:ro")
    ARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/qwen4-dflash2\",\"num_speculative_tokens\":7$DKV}")
    MTP=dflash2-k7 ;;
  *) echo "SPEC=mtp|dflash2"; exit 1 ;;
esac
[ -n "${CG_MAX:-}" ] && ARGS+=(--compilation-config "{\"max_cudagraph_capture_size\":$CG_MAX}")
[ -n "${MNBT:-}" ] && ARGS+=(--max-num-batched-tokens "$MNBT")
[ -n "${PREFIX_UNIT:-}" ] && ARGS+=(--prefix-match-unit "$PREFIX_UNIT")

MOUNTS=(${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"})
declare -A MSRC=(); MORDER=()   # container path -> overlay file; a later overlay replaces an earlier one's file
for o in ${OVERLAYS:-}; do
  [ -d "$HERE/patches/$o" ] || { echo "no overlay patches/$o"; exit 1; }
  # the dflash2 overlay mounts files built from the pinned image + diff (patches/dflash2/apply_dflash2_patch.sh)
  if [ "$o" = dflash2 ] && [ ! -f "$HERE/patches/dflash2/build/patched/vllm/models/qwen4_exp/nvidia/model.py" ]; then
    IMAGE="$IMAGE" OUT="$HERE/patches/dflash2/build" bash "$HERE/patches/dflash2/apply_dflash2_patch.sh" || exit 1
  fi
  while read -r src dst; do
    [ -z "$src" ] || [ "${src:0:1}" = "#" ] && continue
    [ -n "${MSRC[$dst]:-}" ] || MORDER+=("$dst")
    MSRC[$dst]="$HERE/patches/$o/$src"
  done < "$HERE/patches/$o/mounts.txt"
  [ -f "$HERE/patches/$o/env" ] && while read -r kv; do [ -n "$kv" ] && [ "${kv:0:1}" != "#" ] && MOUNTS+=(-e "$kv"); done < "$HERE/patches/$o/env"
done
for dst in ${MORDER[@]+"${MORDER[@]}"}; do MOUNTS+=(-v "${MSRC[$dst]}:$dst:ro"); done

VLLM_EXTRA=${VLLM_EXTRA:-}; EXTRA_ENV=${EXTRA_ENV:-}
CMD=(docker run -d --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --shm-size 16g -p "127.0.0.1:$PORT:8000"
     -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 -e VLLM_USE_RUST_FRONTEND=1 -e TRITON_CACHE_DIR=/root/.cache/triton
     -v "$CACHE_DIR":/root/.cache -v "$MODEL_DIR":/models/model:ro
     ${MOUNTS[@]+"${MOUNTS[@]}"} ${EXTRA_ENV//,/ }
     "$IMAGE" /models/model "${ARGS[@]}" ${VLLM_EXTRA//,/ } "$@")   # VLLM_EXTRA: extra vLLM flags, comma-separated
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi

[ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "no model in $MODEL_DIR"; exit 1; }
if [ "${FORCE:-0}" != 1 ]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-0}" -gt 500 ] && { echo "GPU$g busy (${used} MiB); free it or FORCE=1"; exit 1; }
  done
fi
# Not bypassed by FORCE: measured peak per server (RAM + swap) 27-28 GiB with overlay pleram, 42 without, 9 with ENGRAM=disk.
# On this 59 GB box, before pleram, a second server alongside exhausted host memory and crashed the machine (2026-12-04 17:25).
# (servers only: test/compile containers from the image run with --entrypoint python3/bash and pin nothing)
others=$(docker ps -q --filter "ancestor=$IMAGE" | xargs -r docker inspect -f '{{.Name}} {{json .Config.Entrypoint}}' 2>/dev/null |
         awk '/vllm/ {sub("^/", "", $1); print $1}' | grep -vx "$NAME" || true)
[ -z "$others" ] || { echo "another server from this image is running ($others); stop it first (NAME=<name> launch/stop.sh)"; exit 1; }
need=45; [[ " ${OVERLAYS:-} " == *" pleram "* ]] && need=30; [ "${ENGRAM:-ram}" = disk ] && need=12
avail_gib=$(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1048576 ))
if [ "$(docker ps -q -f name="^${NAME}$")" = "" ] && [ "$avail_gib" -lt "${MIN_HOST_GIB:-$need}" ]; then
  echo "only ${avail_gib} GiB host RAM available; this server needs ~${MIN_HOST_GIB:-$need} GiB (MIN_HOST_GIB; ENGRAM=disk needs less)"; exit 1
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$HERE/logs"
printf '%q ' "${CMD[@]}" > "$HERE/logs/$NAME.last_cmd.txt"; echo >> "$HERE/logs/$NAME.last_cmd.txt"
"${CMD[@]}"
echo "started $NAME on 127.0.0.1:$PORT (MTP=$MTP KV=${KV:-auto} ENGRAM=${ENGRAM:-ram} OVERLAYS='${OVERLAYS:-}'); docker logs -f $NAME"
