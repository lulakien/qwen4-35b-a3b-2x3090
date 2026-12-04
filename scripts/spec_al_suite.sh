#!/usr/bin/env bash
# DFlash2 / MTP acceptance on the model-card prompt sets (bench/spec_al_bench.py) for both profiles:
# thinking on greedy, thinking on T=1.0, thinking off greedy, plus a DFlash2 tap A/B. Holds the GPU lock; results in
# results/spec_al/. A watchdog logs host memory, swap and GPU state every 2 s (fsynced, survives a crash) to
# results/spec_al/memwatch.csv and stops the server if MemAvailable falls below WATCH_MIN_GIB (default 3).
set -u
cd "$(dirname "$0")/.."
exec 9>/tmp/qwen4-gpu.lock; flock 9
mkdir -p results/spec_al
N=${N:-40}

watch_mem() {
  local f=results/spec_al/memwatch.csv min_kib=$(( ${WATCH_MIN_GIB:-3} * 1048576 ))
  echo "time,mem_avail_kib,swap_free_kib,shmem_kib,gpu_mem_mib" >> "$f"
  while sleep 2; do
    local avail swap shm gpu
    avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    swap=$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)
    shm=$(awk '/^Shmem:/ {print $2}' /proc/meminfo)
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/)
    echo "$(date +%T),$avail,$swap,$shm,$gpu" >> "$f"; sync "$f"
    if [ "$avail" -lt "$min_kib" ]; then
      echo "$(date +%T) MemAvailable ${avail} KiB < limit: stopping server" | tee -a "$f"
      launch/stop.sh >/dev/null 2>&1
    fi
  done
}
watch_mem & WATCH=$!
trap 'kill $WATCH 2>/dev/null; launch/stop.sh >/dev/null 2>&1' EXIT

boot() {  # profile launcher, log name, extra env...
  local prof=$1 log=$2; shift 2
  launch/stop.sh >/dev/null 2>&1
  env FORCE=1 "$@" launch/$prof.sh > "results/spec_al/launch_$log.txt" 2>&1 || { echo "launch $log failed"; return 1; }
  for _ in $(seq 1 120); do sleep 5; curl -sf localhost:8020/v1/models >/dev/null && return 0; done
  echo "server $log not ready"; return 1
}

for prof in agent general; do
  boot $prof $prof || continue
  python3 bench/spec_al_bench.py --n $N --out results/spec_al/${prof}_think_t0.json
  python3 bench/spec_al_bench.py --n $N --temperature 1.0 --out results/spec_al/${prof}_think_t1.json
  python3 bench/spec_al_bench.py --n $N --no-thinking --out results/spec_al/${prof}_nothink_t0.json
done
# A/B: DFlash2 tap on the mean of the raw HC streams instead of the mixed block input (README of the tap patch)
if boot agent agent_streams_mean EXTRA_ENV=-e,QWEN4_DFLASH_TAP=streams_mean; then
  python3 bench/spec_al_bench.py --n 20 --out results/spec_al/agent_streamsmean_think_t0.json
fi
