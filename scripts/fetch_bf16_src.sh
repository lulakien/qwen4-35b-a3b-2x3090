#!/usr/bin/env bash
# Fetch the BF16 shards of Qwen/Qwen4-35B-A3B that the W4A16 build needs (11..33; 1..10 hold only the BF16
# n-gram table, which we take as FP8 from Qwen's FP8 repo). In shard order, 2 in flight, so the quantizer
# (--wait --delete-src) can stream them. Pinned revision.
set -u
REV=${REV:-c93e56b88723044caa5fb44d752795e41f7a0cc8}  # 2026-12-07 MTP update; shards 11-30 are identical to 849378c
DST=${DST:-$HOME/ai/models/qwen4-35b-a3b-bf16-src}
export HF_TOKEN=$(cat ~/ai/huggingface/token) HF_HUB_DISABLE_XET=1
cd "$DST"
hf download Qwen/Qwen4-35B-A3B --revision $REV --local-dir . --exclude '*.safetensors' >/dev/null 2>&1
seq 11 33 | xargs -P2 -I{} sh -c 'f=$(printf "model-%05d-of-00033.safetensors" {}); for t in 1 2 3 4 5; do hf download Qwen/Qwen4-35B-A3B "$f" --revision '$REV' --local-dir . >/dev/null 2>&1 && { echo "$(date +%T) ok $f"; break; }; echo "$(date +%T) retry $f"; sleep 10; done'
echo "$(date +%T) all done"
