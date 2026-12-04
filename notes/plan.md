# Qwen4-35B-A3B on 2x RTX 3090: plan and decisions (2026-12-04)

## Checkpoint decision
Real stored size (safetensors headers, pinned revisions):

| part | BF16 `Qwen/Qwen4-35B-A3B@849378c` | FP8 `Qwen/Qwen4-35B-A3B-FP8@4d35041` |
|---|---|---|
| routed experts (40 layers + MTP) | 66.0 GB | 33.0 GB (block FP8 128x128) |
| n-gram (PLE/Engram) table, layer 1 | 41.0 GB | 20.5 GB (FP8) |
| everything else (attn, GDN, shared expert, HC, embed, lm_head, vision, MTP dense) | ~6.6 GB | ~6.7 GB (BF16) |
| total | 113.6 GB | 60.2 GB |

Box: 2x24 GB VRAM, 59 GB RAM, 156 GB free disk, ~10 MB/s download.
- BF16 baseline/offload: GPU-resident part alone is 72.7 GB > 48 GB VRAM, and the BF16 table is 41 GB of pinned RAM out of 59 GB. Not viable.
- FP8 as shipped: ~19.9 GB/GPU of weights at TP2 before KV, CUDA graphs and activations; FP8 has no tensor-core path on sm_86 (Marlin W8A16 or dequant). At best a short-context toy. Not a useful baseline.
- **Chosen: our own W4A16**: INT4 (group 32, symmetric RTN + MSE clip search) routed experts quantized from Qwen's BF16 shards 11-33, everything else BF16 unchanged, and Qwen's own FP8 n-gram table copied byte-for-byte (FP8 shards 1-11). About 12 GB/GPU of weights. Same method as tonyd2wild's recipe, so its published NLL/needle numbers work as a cross-check.
- Download: BF16 shards 11-33 (~74 GB) + FP8 shards 1-11 (~21 GB). The quantizer streams each BF16 shard and deletes it once quantized (`--wait --delete-src`).

## Engine
`vllm/vllm-openai@sha256:63a160da…` (tag `qwen4`), vLLM 0.1.dev26393+gf247de72b, torch 2.14.0+cu132, triton 3.8.0, flashinfer 0.7.6.
SGLang day-0 support targets NVFP4/Blackwell; no Ampere-verified path, so it is not used.
tonyd2wild's recipe (same image digest) shows that QSA Triton, GDN FLA Triton and Marlin MoE run on sm_86. Our code study (notes/vllm-qwen4-sm86.md) found no unguarded sm_90+/sm_100 kernel on the path.

## Baseline (pinned)
`launch/serve.sh` defaults: TP2, PCIe without P2P (`NCCL_P2P_DISABLE=1`), BF16 KV, n-gram table in pinned RAM (`ENGRAM=ram`), text-only, MTP=1, 262144 max-model-len, util 0.94, max-num-seqs 8, prefix caching on, port 8020, container `qwen4-w4a16`.

## Benchmarks (bench/, results/<label>/)
agent_stream (short/16K/64K/131K/[262K], cold vs warm TTFT, prefill, decode, latency distribution, prefix hits, acceptance), decode_ab (prose/code, 1 and 4 streams), toolcall_parity, needle, greedy_ref, nll, telemetry.
Matrix: MTP off/1/3; KV bf16/fp8; ENGRAM ram/disk.

## Optimization candidates (pick by profile)
1. TP2 all-reduce over PCIe: 83 ARs + 3 AGs per decode step; 80 x 32 MB per 8K prefill chunk. Overlay `patches/hostar` (bit-exact, 13 -> 9 us per small AR in the standalone test).
2. lm_head runs twice per step with MTP (508 MB/rank bf16 per pass): int8 W8A16 Triton (numerics change, opt-in).
3. QSA Triton tile table is untuned for sm_86; indexer top-k width is set by max_model_len.
4. Engram: RAM vs disk vs THP.
5. DFlash2 drafter (`patches/dflash2`, `SPEC=dflash2`) for code-heavy agent streams; tonyd2wild measured +76% on code.
