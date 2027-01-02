# Qwen4-35B-A3B on 2x RTX 3090: report (2026-12-04)

Workspace: `~/ai/qwen4-35b-3090`. All numbers were measured on this box: 2x RTX 3090 (sm_86, PCIe gen4 x8 each, PHB, no NVLink and no P2P), driver 620.85.02, 280 W cap, gpu-unlock module loaded, Ryzen 7 9700X, 59 GB RAM.
Inkling containers and ports (8010-8013) were not touched. The Qwen server is the container `qwen4-w4a16` on `127.0.0.1:8020`.

## TL;DR

| | stock baseline (MTP=1) | **`launch/general.sh`** | **`launch/agent.sh`** |
|---|---|---|---|
| decode, 1 stream, prose / code (greedy, tok/s) | 180 / 203 | **355 / 460** (+97% / +127%) | 328 / **622** (+82% / +206%) |
| decode, 1 stream, prose / code (sampled) | 178 / 201 | 313 / 423 | 293 / 567 |
| 4 streams aggregate, prose / code (tok/s) | 536 / 617 | 887 / 1,190 | 785 / **1,271** |
| agent stream decode at 16K / 64K / 131K / 262K | 199 / 199 / 196 / 191 | 437 / 455 / 428 / 441 | 566 / 538 / 373 / 398 |
| cold TTFT 16K / 64K / 131K / 262K (s) | 2.19 / 9.03 / 18.5 / 38.9 | 1.22 / 5.04 / 10.7 / 23.4 | **1.20 / 4.99 / 10.5 / 22.9** |
| cold prefill at 64K (tok/s) | 7,278 | 13,044 | 13,166 |
| warm agent-turn TTFT at 16K / 64K (s, prefix hit) | 0.071 / 0.119 | 0.112 / 0.134 | 0.079 / 0.083 |
| needles 16K/64K/128K/250K (3 codes each) | 1/3*, 3/3, 3/3, 3/3 | 3/3 all | 3/3 all |
| NLL, 6 fixed texts (885 tokens) | 0.984-0.988 | 0.978 | 0.978 |
| tool-call stream/non-stream parity | pass** | pass | pass |
| KV pool (tokens) at 262K max-model-len | 651,295 | 608,917 | 606,076 |

\* harness bug: the answer budget (64 tokens) cut the answer short. Fixed to 256; 3/3 at every length since.
\** passed once the harness tolerated engine nondeterminism (see Correctness).

Profile numbers are `results/final7_*` (round 7, 2027-01-02: draft length chosen per step, resume states kept with their chat, screened lm_head, 64-token resume points; `notes/speed-round7.md`). Round 6 is `results/final6_*` (2026-12-29: row-sharded hyper-connections in prefill, lazy GDN state, sliced lm_head, checksummed host all-reduce, dari-ai's agent drafter; `notes/speed-round6.md`). Round 5 is `results/final5_*` (2026-12-05: trimmed draft vocabulary, HC weight L2 prefetch from the all-reduce, `1x2048` gate plan, copy-engine logits all-gather, prefill attention split per part; see `notes/speed-round5.md` and `notes/attn-split.md`). Round 4 (hostll, gdn86, hcfuse, moefast, pov pipelining, replicated MTP fc, int8 DFlash2 body; `notes/speed-round4.md`) is `results/full4_*`, before it `results/final3_*` and `results/final2_*`. DFlash2 decode varies from turn to turn with acceptance length: 2.9-5.5 tokens per step on the same build, at an unchanged ~93-98 steps/s. Single agent-stream values can therefore move ±25% between runs.

- **general**: MTP k=2, int8 draft head, int8 dense projections (`w8dense`), skinny GEMMs, host/copy-engine all-reduce, prefill all-reduce overlap (`pov`), QSA tuning, 8192-token prefill chunks. Best for mixed chat, prose and tool use.
- **agent**: the same overlays with a DFlash2 drafter (k=7; dari-ai's agent-tuned one if present, else RadixArk's) instead of MTP. 2.8× the stock speed on code; prose ~15% slower than general; 4-stream prose ~40% slower.
- `w8dense` is the only overlay that changes model numerics beyond kernel summation order. Against the BF16-dense server, mean |Δlogprob| is 0.030 vs a 0.026 A/A floor, top-1 agreement 98.2% vs 98.6%, and NLL is identical (section 7). Leave it out of `OVERLAYS` for BF16-exact dense weights; the previous BF16-dense profile numbers are `results/final_*`.
- **long1m** (`launch/long1m.sh`) = the general overlays (including w8dense and pov) with FP8 KV, max-model-len 1,048,576, 4096-token chunks, 2 sequences and util 0.95. The KV pool was 1,284,140 tokens in the older runs below. Results (`results/ctx1m_general_pov/`):
  - round 7: KV pool 1,365,441; agent stream at 1M: cold 134.0 s (7,449 tok/s), warm turn 0.72 s, decode 282 tok/s (one run, `results/r7_ctx1m/`). The warm turn was 0.45 s in the older run; the cause of the difference was not checked;
  - round 6: 999K-token needle 3/3, cold TTFT 134.7 s, KV pool 1,323,749 (`results/r6_checks/r6_long1m_needle.json`); the lines below are older;
  - 1.04M-token needle: 3/3, cold TTFT 168 s (176 s without pov, `results/ctx1m_general_w8/`);
  - agent stream at 1M: cold 161 s (6,217 tok/s; 168 s without pov); warm turn 0.45 s (996,608 cached tokens);
  - decode at 1M depth: 223 tok/s.
  - Earlier BF16-dense runs: 1.16M pool, decode at 1M 171-187 tok/s; with `SPEC=dflash2`: 228 tok/s, needle 3/3, warm turn 0.30 s.

Everything beyond stock is opt-in (overlays under `patches/`, bind-mounted read-only over the pinned image). `launch/serve.sh` with no env still launches the stock baseline.

## 1. Checkpoint decision

Checkpoint sizes came from the safetensors headers (`meta/`). "35B" excludes 20.5B n-gram parameters and 2B MTP parameters; there are 56.8B stored parameters.

| part | BF16 `Qwen/Qwen4-35B-A3B@849378c` | FP8 `Qwen/Qwen4-35B-A3B-FP8@4d35041` |
|---|---|---|
| routed experts (40 layers + MTP) | 66.0 GB | 33.0 GB (block FP8) |
| n-gram (PLE/Engram) table | 41.0 GB | 20.5 GB |
| everything else | ~6.6 GB | ~6.7 GB (BF16) |
| total | 113.6 GB | 60.2 GB |

- **BF16/offload baseline: not viable.** The GPU-resident part alone is 72.7 GB against 48 GB of VRAM, and the BF16 table needs 41 GB of pinned RAM out of 59 GB.
- **FP8 as shipped: not viable either.** It needs about 19.9 GB/GPU before KV and graphs, and sm_86 has no FP8 tensor cores.
- **Built: our own W4A16** (`~/ai/models/qwen4-35b-a3b-w4a16-fp8ple`, 45.7 GB):
  - routed experts quantized to INT4 from Qwen's BF16 shards (symmetric, group 32, RTN with a per-group MSE clip search; mean relative RMSE 0.090);
  - everything else is Qwen's BF16, unchanged;
  - the n-gram table is Qwen's own FP8 table, hard-linked byte-for-byte.
  - The quantizer is tonyd2wild's MIT script (copied to `quant/`, plus a `PROVENANCE.json`). Source shards were streamed and deleted as they were quantized; only the FP8 table shards (`~/ai/models/qwen4-35b-a3b-fp8`, 20 GB, hard links) stay on disk.
  - This is the same method as tonyd2wild's published checkpoint. That checkpoint was used only as a reference and never downloaded.

Rebuild (≈2.3 h at the ~10 MB/s link here; the quantizer streams as shards arrive):
```bash
scripts/fetch_bf16_src.sh   # BF16 shards 11-33 at the pinned revision
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir ~/ai/models/qwen4-35b-a3b-fp8 model-0000{1..9}-of-00033.safetensors model-0001{0,1}-of-00033.safetensors model.safetensors.index.json config.json
docker run --rm --gpus '"device=0"' --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/quant:/q:ro -v ~/ai/models:/m \
  --entrypoint python3 vllm/vllm-openai@sha256:63a160da... /q/quantize_w4a16.py --bf16 /m/qwen4-35b-a3b-bf16-src \
  --fp8 /m/qwen4-35b-a3b-fp8 --out /m/qwen4-35b-a3b-w4a16-fp8ple --sizes /q/sizes_bf16.json --sizes-fp8 /q/sizes_fp8.json --wait --delete-src
```

### Updating the MTP weights (2026-12-07)

Qwen replaced the MTP weights in `Qwen/Qwen4-35B-A3B@c93e56b` ("Update MTP weights (1207)"). Against `849378c` only
BF16 shards 31-33 changed (the index, config and shards 1-30 are byte-identical, checked by LFS sha256), and the
quantizer maps them one-to-one to `model-w4a16-00021..23`. `scripts/fetch_bf16_src.sh` now fetches `c93e56b`, so new
builds get it. To update an older build, rebuild just those three shards into a copy of it (unchanged shards are
hard-linked, so the copy costs ~5 GB; the small metadata files must be real copies because the quantizer rewrites
them):
```bash
cd ~/ai/models
mkdir qwen4-35b-a3b-bf16-mtp1207 && HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --local-dir qwen4-35b-a3b-bf16-mtp1207 model-000{31,32,33}-of-00033.safetensors model.safetensors.index.json config.json
O=qwen4-35b-a3b-w4a16-fp8ple N=$O-mtp1207; mkdir $N
for f in $O/*; do case $f in *.safetensors) ln $f $N/;; *) cp -a $f $N/;; esac; done
rm $N/model-w4a16-0002{1,2,3}.safetensors*
docker run --rm --gpus '"device=0"' --user $(id -u):$(id -g) -e HOME=/tmp -v ~/ai/qwen4-35b-3090/quant:/q:ro -v ~/ai/models:/m \
  --entrypoint python3 vllm/vllm-openai@sha256:63a160da... /q/quantize_w4a16.py --bf16 /m/qwen4-35b-a3b-bf16-mtp1207 \
  --fp8 /m/qwen4-35b-a3b-fp8 --out /m/$N --only-shards 31,32,33
MODEL_DIR=~/ai/models/$N launch/general.sh
```
Quantize on the GPU like the original build: on the CPU some expert tensors in shard 31 round differently (reported in
[#1](https://github.com/lulakien/qwen4-35b-a3b-2x3090/issues/1)). Effect on the general profile (MTP-2, ABBA, `experiments/matrices/matrix_mtp1207.txt`, `results/gen_mtp1207_*`;
target outputs unchanged: NLL 0.9859 in all runs, tool parity PASS):

| | old MTP (`old`, `old2`) | new MTP (`new`, `new2`) | new MTP, k=3 (`k3`, one run) |
|---|---|---|---|
| 1 stream greedy, prose / code (tok/s) | 302-305 / 376-379 | 304-310 / **402-410** | 308 / **445** |
| 1 stream sampled, code (tok/s) / accept len | 365-369 / 2.45-2.50 | 386-402 / 2.60-2.71 | 424 / 3.15 |
| 4 streams, prose / code (tok/s) | 732-754 / 920-939 | 739-773 / **1,022-1,036** | 676 / 1,032 |
| decode step, prose greedy (ms) | 6.57-6.63 | 6.61-6.64 | 7.31 |

Code +7% on one stream and +11% on four, prose unchanged. k=3 adds another ~9% on single-stream code but loses
~10% on 4-stream prose and 8K KV tokens, so the general profile stays at k=2 (`MTP=3` is a switch).

## 2. Engine and pins

- Image `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (tag `qwen4`): vLLM 0.1.dev26393+gf247de72b, torch 2.14.0+cu132, triton 3.8.0, flashinfer 0.7.6, python 3.14. Pinned in `launch/image.env`.
- Upstream Ampere status:
  - The vLLM day-0 recipe covers Hopper and Blackwell only. NVFP4 KV needs SM89 or newer, so on sm_86 QSA runs `QWEN4_EXP_QSA_TRITON` for both prefill and decode.
  - GDN runs FLA Triton; routed experts run `MarlinExperts` (int4).
  - The code study (`notes/vllm-qwen4-sm86.md`) found no unguarded sm_90/sm_100 kernel on the path. This was the Inkling failure mode, and it does not occur here.
  - SGLang day-0 targets NVFP4 on Blackwell and was not tried.
- tonyd2wild's day-0 dual-3090 recipe (cloned to `ref/`, commit f096eab) was used as a reference only. Our numbers are higher than his no-NVLink tier: 180/203 vs his 151 tok/s, partly from text-only mode and gpu-unlock.
- Server baseline (`launch/serve.sh`):
  - TP2, `--disable-custom-all-reduce`, `NCCL_P2P_DISABLE=1`, BF16 KV;
  - n-gram table in pinned RAM (Engram `cpu_offload`, the vLLM default; ~10 GB/rank);
  - `--language-model-only`, 262,144 max-model-len, util 0.94, max-num-seqs 8, prefix caching on;
  - qwen4 tool and reasoning parsers, MTP k=1.

## 3. What was carried over from earlier work (an Inkling model deployment on the same box; notes not published)

- Pin the image by digest and the checkpoint by revision.
- Apply patches as read-only bind-mounted overlays with stock sha256 and diffs; never rebuild the image.
- Nonce-prefixed cold prompts, forced output lengths, `/metrics` deltas for acceptance and prefix hits, 1 Hz telemetry.
- Re-validate the measurement rig when a result looks too good.
- Port the host-memory TP2 all-reduce for no-P2P cards. Its kernel was reused unchanged.
- Did not apply: the Inkling sm_100-only kernel ports (none were needed here), DSpark, and the SCONV tail manager (GDN state is fixed-size).

## 4. Benchmark harness (`bench/`, stdlib only)

| script | measures |
|---|---|
| `agent_stream.py` | one coding-agent stream: system prompt + 6 tool schemas + synthetic repo context at short/16K/64K/131K/262K; cold (nonce) vs warm (same prefix + new turn); TTFT, prefill tok/s, decode tok/s, per-token/chunk latency p50/p90/p99/max, prefix hits, acceptance |
| `decode_ab.py` | prose and code prompts, 512 forced tokens, 1 and 4 streams, greedy and sampled, acceptance length and per position |
| `toolcall_parity.py` | streamed vs non-streamed tool calls (weather; multi-line shell with quotes; thinking on) |
| `needle.py` | 3 planted codes at 10/50/90% depth |
| `greedy_ref.py` | temp-0 token and logprob comparison against a recorded stock reference |
| `nll.py` | teacher-forced NLL on 6 texts identical to the reference recipe |
| `telemetry.py` | 1 Hz GPU and host CSV |

Commands: `scripts/fullsuite.sh LABEL "ENV..."` (boot + `bench/run_suite.sh`), `scripts/matrix.sh FILE` (reduced suite per config), `scripts/table.py LABELS...`.
Raw results are in `results/<label>/`. The tables in this report come from `results/final_table.md`, `results/all_configs_table.md` and `results/mtp_acceptance.md`.

## 5. Profiles (what the trace said)

Stock decode, MTP=1, rank 0 (`results/profile/decode_mtp1_rank0.md`):
- dense BF16 GEMMs 60% (cuBLAS wmma 16x16 / split-K at M=1-4, 250-780 GB/s);
- NCCL 13.6% (83 all-reduces + 3 all-gathers per step, ~13 µs each);
- Marlin MoE 9%; hyperconnection kernels 3%; QSA 1.4%; GDN 0.7%;
- n-gram gather 0.3%: Engram locality is not a bottleneck with the table in RAM.

The lm_head (508 MB/rank) runs on every target pass and on every draft pass.

16K cold prefill (`results/profile/prefill16k_rank0.md`):
- NCCL all-reduce 37% (4.5 MB each, ~7.6 GB/s through host SHM);
- Marlin MoE 15%; QSA sparse attention 12% (GB300 tile table, 1 CTA/SM on sm_86); GEMMs 19%.

Cold prefill with `pov`, 23,853 tokens (3 chunks of 7,616 plus 1,005), rank 0 (`results/profile/prefill_pov_rank0.md`):
- The copy-engine all-reduce moves ~20 GB per window at 14.9 GB/s, about the PCIe gen4 x8 limit. That is ~715 ms of transfer against ~650 ms of hyper-connection + MoE compute that can hide it.
- The compute stream still idles ~530 ms, mostly waiting before the first attention part and after the last MoE part. Attention cannot overlap, because each layer needs the previous layer's fully reduced MoE output.

Prefill roofline, with gpu_unlock giving ~92 TFLOPS BF16 per GPU at 280 W (user-measured):
- The model needs ~6.3 GFLOP per token at 64K (config arithmetic: ~2.8B active GEMM parameters plus attention and indexer), so the compute roofline is ~29K tok/s. The measured 9.5-9.9K tok/s is ~33% of it.

| kernel class (rank 0, 2,418 ms wall) | ms | achieved |
|---|---|---|
| Marlin W4 MoE (8 routed + shared, 41 layers) | 375 | ~74 TFLOPS (~80%) |
| dense GEMMs (cuBLAS; w8dense dequantizes for prefill) | 564 | ~56 TFLOPS (~61%) |
| QSA sparse prefill attention | 313 | ~13 TFLOPS (~14%) |
| HC, norms, elementwise, other small kernels (memory-bound) | ~550 | |
| exposed all-reduce | ~560 | |

Achieved TFLOPS = config FLOPs / measured kernel time (estimates). Remaining levers: a tensor-core block-sparse QSA prefill kernel (~8-10%), fusing the HC/norm/elementwise chain (~8-12%), and cross-layer all-reduce pipelining (~15-20%). Together that is roughly 14-17K tok/s.

## 6. Optimizations (each opt-in, measured in order)

| step | change | effect (single stream unless noted) |
|---|---|---|
| `patches/skinny86` | Triton split-K skinny BF16 GEMM for M≤16 through Qwen4's own `low_latency_gemm` hook (the CuTe-DSL skinny GEMM rejects sm_86). Per-(N,K,M) plans tuned on this GPU; no plan means cuBLAS. Deterministic (no atomics) | 1.05× to 3.4× per GEMM (`patches/skinny86/tune_report.jsonl`); decode prose 180→193, code 203→217 (+7%) |
| `patches/hostar` | mapped-host-memory TP2 all-reduce/all-gather for ≤256 KB / 512 KB (Inkling kernel ported to this build), bit-exact vs NCCL, CUDA-graph safe | +7%: prose 193→207, code 217→232 |
| MTP k=2 | acceptance per position 0.65/0.30 prose, 0.89/0.61 code | code 234→255-260, prose flat |
| `patches/draftw8` | the MTP (or DFlash2) drafter scores through a private int8 per-channel copy of the lm_head (Triton W8A16 GEMV). Target head untouched, so outputs keep the target distribution | +8%: prose 204→221, code 260→277; acceptance unchanged |
| `MNBT=8192` | `--max-num-batched-tokens 8192`; vLLM defaults to 2048 with spec decode | cold prefill +16% (64K 9.1→7.8 s); KV pool 610K→505K |
| `patches/qsa86` | sm_86 QSA tiles (BLOCK_N 16, 4 warps) for prefill and 5-24-row decode; outputs within 1 bf16 ulp | QSA prefill kernel 1.2-1.37×; with ceAR, +5-7% prefill |
| `patches/hostar_ce` | hostar plus a copy-engine all-reduce for prefill-size tensors (D2H/H2D pieces with stream write/wait-value semaphores), bit-exact vs NCCL | 4.5 MB AR 626→554 µs, 32 MB 4.20→3.46 ms |
| `SPEC=dflash2` (agent) | RadixArk DFlash2 drafter + tonyd2wild's 2-file tap patch (`patches/dflash2`) | code 277→410 (acceptance length 4.3-4.8 of 8); prose -9%; 4-stream prose -22% |
| `patches/w8dense` (with skinny86) | int8 per-output-channel weights for the GDN, QSA, HC, shared-expert and MTP-fc projections, quantized at load (frees ~1.3 GB/GPU). Decode uses a tuned int8 variant of the skinny kernel (`plans_w8_sm86.json`; 1.1-1.45× faster than the generic W8 kernel, up to 1.76× faster than the BF16 skinny GEMM). Prefill dequantizes and uses cuBLAS | general prose/code 222→256 / 277→318; agent 202→222 / 410→488; KV pool +80K tokens; prefill unchanged |
| `patches/pov` (with hostar_ce) | prefill all-reduce overlap. Attention and MoE are built without their internal all-reduce; the decoder tail runs as one custom op that splits chunks of ≥1024 tokens in two and overlaps each half's copy-engine all-reduce (async `start`/`finish`, 4 host slots) with the other half's HC + MoE compute. Smaller batches, decode included, take the plain path | cold prefill +8-9% (general 64K 7.50→6.90 s, 16K 1.82→1.67 s; agent 64K 7.17→6.58 s). Decode and per-step cost unchanged. Logprob vs w8 reference: mean \|Δ\| 0.0256, top-1 98.1% (A/A floor 0.026 / 98.6%) |
| `patches/hostll` (after hostar_ce) | low-latency host all-reduce for ≤16 KB: 8-byte words of {data, sequence flag} written with 16-byte stores, the reader polls the flags (no fence, no separate flag round trip); same fp32 add, bit-identical | 3x2048 bf16 AR 11.3→8.2 µs; general step 7.756→7.646 ms |
| `patches/gdn86` | GDN MTP decode (≤2 requests) through the image's Triton V-tiled update + gated-RMSNorm kernels instead of the 16-CTA C++ kernel | step 7.646→7.541 ms (general), 9.647→9.449 (agent) |
| `patches/hcfuse` (with w8dense) | the HC mix (int8 down GEMV, SiLU, up GEMV, sigmoid gate, 4-stream mix) in one Triton launch for 1≤M≤16; error vs fp64 identical to the unfused chain, deterministic | 15.2→11.9 µs per mix; step 7.541→7.297 (general), 9.449→9.242 (agent) |
| `patches/moefast` (`QWEN4_MOEFAST_FUSE=0`) | small-M MoE routing: softmax top-k + Marlin alignment in one kernel after the gate GEMM, bitwise-equal ids/weights to stock, deterministic alignment at every M (detalign's kernel above M=8) | routing 10.8→6.6 µs/layer; step -0.11 ms (general), -0.13 to -0.19 (agent); makes `DET=1` routing free |
| `pov` pipelining (`QWEN4_POV_PIPE=1`, `QWEN4_POV_PRE=1`) | each part's MoE all-reduce feeds the next layer's attention HC mix (and, on GDN layers, its in_proj GEMMs, written into row slices) as soon as it lands, so the other part's transfer overlaps it; hidden streams travel as parts, no `torch.cat` | 64K cold 6.87→6.49 s, 16K 1.66→1.57 s; 2 parts beat 3/4 |
| replicated MTP fc (`QWEN4_MTP_FC_REPL=1`, draftw8 env) | `fc_embedding`/`fc_hidden` (2048x2048) replicated instead of column-sharded: no all-gather per MTP pass and no 2.4 + 9.6 ms NCCL all-gathers per prefill chunk; 8 MB/GPU int8 | 64K cold -0.6%; decode ~flat |
| int8 DFlash2 drafter body (`QWEN4_DRAFT_BODY_W8=1`, draftw8 env) | the drafter's own projections (except `qkv_proj`, read raw by its fused context-K/V GEMM) use w8dense's W8A16 method; only proposals change | agent step 9.110→8.944 ms, prose 240→250 tok/s |
| `DET=1` row sort (`patches/determinism`) | QSA top-k id sort as one in-place Triton launch per row (`torch.equal` to `torch.sort`) | 22.4→2.7 µs per call; `DET=1` now costs ~0.03 ms/step |
| trimmed draft vocabulary (`QWEN4_DRAFT_VOCAB`, draftw8 env; round 5) | both drafters score only the 98,304 most frequent tokens (+ the 33 special ones; 99.9-99.97% held-out coverage of prose, code and Turkish), int8 rows split evenly over TP, only slice logits / top-k pairs gathered. Proposals only: the target verifies every token | general step 7.18→6.84 ms; agent 8.94→8.72; KV pool +11K tokens (the full-vocab int8 draft copy is gone) |
| `1x2048` skinny plan + 16-byte-aligned draft slices (round 5) | the shared-expert gate GEMV leaves cuBLAS dot+reduce; the draft slices take the host all-gather instead of NCCL | general 6.84→6.83 / code 6.97→6.88 ms |
| HC weight L2 prefetch (`HOSTAR_PF_BLOCKS=16`, `HOSTAR_PF_DELAY_NS=1500`, `QWEN4_HC_PREFETCH=1`; round 5) | each fused HC mix names the next mix's 4.3 MB of int8 weights; extra CTAs of the next all-reduce sleep 1.5 µs, then `prefetch.global.L2` them while the all-reduce waits on PCIe. A hint: bit-exact | general 6.83→6.67 ms (-2.3%), agent 8.65→8.57 |
| copy-engine logits all-gather (`VLLM_CE_ALLGATHER=1`, hostar_ce env; round 5) | the eager target-logits gather (745 KB/rank general, 1.99 MB agent) through the copy-engine pieces instead of NCCL; pure copies | general -0.03 to -0.05 ms/step, agent -0.04 to -0.11 |
| prefill attention split (`QWEN4_POV_ATTN_SPLIT`, `_SPLIT_QSA`, `QWEN4_POV_PRE_QSA`, pov env; round 5) | GDN chunk scan per part with the state handed over, QSA per query-row range; each part's out_proj all-reduce starts as soon as its attention is done, pipelined into the previous layer's tail. Bitwise equal to the unsplit kernels in standalone tests (`notes/attn-split.md`) | 64K cold 6.51→6.15 s (-5.7%), 16K 1.58→1.48 s; decode unchanged |

MTP sweep (`results/mtp_acceptance.md`): extra draft positions cost about 1.3-1.4 ms per step, while acceptance per position falls to 0.66 / 0.27 / 0.08 (prose) and 0.89 / 0.61 / 0.23 (code).

Speculative decoding on the final profiles (`results/spec_latency/summary.md`). Per-step GPU time, 1 stream:
- general (MTP-2): verifier 6.55 ms for 3 tokens, drafter 1.20 ms for 2 passes;
- agent (DFlash2): verifier 8.15 ms for 8 tokens, drafter 1.25 ms for 1 block pass;
- spec off: 5.75 ms per token (174 tok/s).

Mean acceptance length, greedy: general 2.04 prose / 2.54 code; agent 2.26 / 4.68.

On the DFlash2 model card's prompt sets (`results/spec_al/summary.md`; thinking on, greedy, concurrency 8), the agent profile reaches the card's acceptance: MT-Bench 2.82 / HumanEval 5.11 / GSM8K 5.98 / MBPP 4.72, against the card's 3.01 / 4.93 / 5.80 / 4.82. MTP-2 gives 2.11 / 2.51 / 2.62 / 2.47. Open-ended chat (MT-Bench) is DFlash2's weak spot: 775 tok/s aggregate vs 972 for MTP-2. The tap patch's `mix` tensor is correct (`streams_mean` drops pooled AL from 4.05 to 2.70). `notes/drafter-training.md` covers fine-tuning the drafter for that gap.

| optimized build | prose tok/s | code tok/s | step cost vs k=0 |
|---|---|---|---|
| k=0 | 143 | 142 | — |
| k=1 | 204 | 230 | +18% |
| k=2 | 201 | 255 | +38% |
| k=3 | 181 | 243 | +57% |

On the stock image: k=0 128/128, k=1 178/201, k=3 165/219.

Other measured options, not adopted:

| option | effect |
|---|---|
| FP8 KV (works on sm_86 via the Triton byte-decode) | KV pool 1.15M tokens vs 654K; decode -6% (169/193 vs 180/203) |
| Engram on disk (`ENGRAM=disk`) | prefill -7-9%; decode -1 to -4% (4-stream -5%) vs RAM; after round 7 on agent: cold 64K +4.5%, recorded agent turns -5% (1 chat) and -9% (4 chats), 8.6 instead of 27.4 GiB of host RAM (`notes/host-ram.md`) |

## 7. Correctness

The engine is not bit-deterministic at temperature 0, even stock vs stock on the same server:
- teacher-forced logprobs differ on every token, mean |Δ| 0.068;
- greedy runs diverge at near-ties: 21.7% token exact match over 8×256 tokens, mean |Δlogprob| 0.197 (`results/mtp1_bf16kv_ram/greedy_ref_aa_compare.json`). tonyd2wild measured the same 0.062 noise floor.

Each change was therefore judged against this A/A band, not by exact match:

| check | general (BF16 dense) | agent (BF16 dense) | general + w8dense | agent + w8dense | stock A/A |
|---|---|---|---|---|---|
| NLL | 0.987 | 0.981 | 0.981 | 0.989 | 0.984-0.988 |
| greedy exact match | 18.6% | 22.7% | 18.7% | 16.7% | 21.7% |
| greedy mean \|Δlogprob\| | 0.218 | 0.207 | 0.224 | 0.219 | 0.197 |

Per-token teacher-forced comparison (`bench/logprob_ref.py`; 4,212 tokens of prose, code, math, news, JSON, Spanish and repo code; `results/general_w8all/logprob_vs_bf16.json`):

| | BF16 dense vs itself (A/A) | w8dense vs BF16 dense |
|---|---|---|
| mean \|Δlogprob\| | 0.026 | 0.030 |
| p99 \|Δlogprob\| | 0.42 | 0.46 |
| top-1 agreement | 98.6% | 98.2% |
| NLL | 0.4519 vs 0.4538 | 0.4519 vs 0.4521 |

- Collectives are bit-exact vs NCCL (standalone tests).
- skinny86 changes only the fp32 summation order; qsa86 changes outputs by ≤1 bf16 ulp; draftw8 cannot change the output distribution.
- w8dense rounds the dense projection weights to int8 per output channel. The effect sits just above the A/A floor and leaves NLL unchanged.
- Tool-call streaming parity passes; it re-runs both modes until A/A nondeterminism is ruled out.
- Needles at 16K/64K/128K/250K pass 3/3 on every profile, with and without w8dense.

`VLLM_BATCH_INVARIANT=1` (bitwise reproducibility, per the vLLM blog) fails at startup on this path: `VLLM batch_invariant mode is not supported for GDN_ATTN`.

**Where the A/A floor came from, and the fix** (`notes/determinism-sm86.md` §9, `patches/detprobe`, `patches/detalign`, `patches/determinism`). An earlier per-layer dump blamed stale input ids at the embedding; that dump only ever saw warm-up steps (prefills of ≤48 tokens replay from CUDA graphs, where Python hooks don't run) and is superseded. A checksum probe on the real requests found two order nondeterminisms:
- **MoE route order.** The stock `moe_align_block_size` scatters each expert's routes with atomics, so their order inside the expert's blocks changes per run, and Marlin MoE's per-row result depends on that placement. Router outputs were bit-identical; a few MoE output rows were not, and that spread through attention. `patches/detalign` is a Triton kernel writing the same layout in route order (tested against the stock op for M = 1-8192, block sizes 8-64).
- **QSA top-k order past ~2K tokens.** Each query attends to at most ~2,051 selected positions; beyond that `persistent_topk` returns the selected set in varying order and the sparse attention sums in that order. `patches/determinism` sorts the ids (`VLLM_QSA_TOPK_SORT=1`). The earlier claim that this only matters past 33K was wrong.

With both (`DET=1` in `launch/serve.sh`), three identical requests with fresh cache salts are bit-identical (`bench/det_check.py`: prompt logprobs over the 4,219-token corpus including a 3,328-token file, and greedy decode of 5 × 256 tokens with MTP/DFlash2, CUDA graphs and async scheduling on):

| | prompt positions exact | decode logprobs exact | decode sequences equal |
|---|---|---|---|
| general | 192 / 4219 | 2 / 1280 | 0 / 5 |
| general, `DET=1` | **4219 / 4219** | **1280 / 1280** | **5 / 5** |
| agent | 182 / 4219 | 4 / 1280 | 0 / 5 |
| agent, `DET=1` | **4219 / 4219** | **1280 / 1280** | **5 / 5** |

Cost (`results/det_ab_table.md`, reduced suite; NLL and tool-call parity unchanged): general greedy prose/code 260/320 → 249/314 tok/s, 4-stream code 855 → 807; agent 232/473 → 221/456, 4-stream code 1021 → 917; cold prefill −0.5%. So it is opt-in. Scope: batch 1 only (a request's bits still depend on what else is in the batch and on prefix-cache hits); FP8 KV/1M and prompts over one 8K chunk not retested; the stock path without our overlays has one more order-dependent op on long prompts (not chased, the profiles never use it).

After round 4 (`notes/speed-round4.md`), moefast does the alignment deterministically and the top-k id sort is one Triton launch, so `DET=1` costs ~0.03 ms/step on the general profile (7.227 vs 7.193 ms; `results/det_pre`), still 4219/4219 and 5/5.

## 7b. Concurrency, multi-agent and 1M context

Concurrency (`bench/concurrency.py`; 256 forced code tokens per stream, greedy), after round 7 (`results/r7_conc_general/`, `results/r7_conc_agent/`; one run each):

| streams | general: total tok/s (per stream) | agent: total tok/s (per stream) |
|---|---|---|
| 1 | 367 (404) | 500 (537) |
| 2 | 600 (357-363) | 782 (425-453) |
| 4 | 1,076 (298-314) | 1,042 (298-314) |
| 8 | 1,502 (199-210) | 1,267 (168-194) |

No errors at 8 streams. From 4 streams on, general is as fast as agent or faster. In the join test (below) at the default 8192 chunk, the newcomer's cold 150K prompt now takes 14.3 s on general, with a longest stall of 0.79 s for the first agent. On agent it takes 11.9 s; the first agent had already finished there, so that run says nothing about stalls.

The same test on the BF16-dense profiles before w8dense (`results/final_*/concurrency.json`):

| streams | general: total tok/s (per stream) | agent: total tok/s (per stream) |
|---|---|---|
| 1 | 242 (252) | 395 (411) |
| 2 | 441 (232-241) | 474 (284-329) |
| 4 | 668 (181-194) | 743 (194-251) |
| 8 | 1,018 (136-143) | 1,151 (150-173) |

No errors and no OOM at 8 streams. Peak memory is 22.2-22.4 of 24.6 GB per card.

**Second agent joins** (same older profiles). The first agent decodes while a newcomer sends a cold 150K prompt; during that prefill the first agent is almost starved, getting one decode step per prefill chunk:

| prefill chunk (`MNBT`) | newcomer cold TTFT | first agent's longest stall |
|---|---|---|
| 8192 (profile default) | 18.0 s | 0.97 s |
| 4096 | 19.0 s | 0.49 s |
| 2048 | 21.3 s | 0.22 s |

Raw data: `results/final_general/concurrency.json`, `results/join_general_mnbt*/`. For several interactive agents sharing the server, use `MNBT=2048 launch/general.sh`; for one agent, 8192 is fastest.

**Soak, 20 minutes on `launch/agent.sh` with w8dense** (`bench/soak.py`, `results/soak_agent/`). Two concurrent agent sessions each grow from 20K to 200K tokens of context. Each turn appends 1-3K tokens of tool output and forces a 300-token answer, then the session restarts.
- 1,458 turns, 0 errors; no OOM, traceback or CUDA error in the server log.
- TTFT per turn: 0.39 s (median) up to 0.46 s at 150K+, with ~98% of the prompt prefix-cached.
- Decode per session with 2 running: median 265 tok/s at <50K, 242 at 50-150K, 215 at 150-200K.
- No drift. Median decode was 233 tok/s in the first quarter and 246 in the last; GPU memory peaked at 22.8 GB in both. GPUs peaked at 72 °C at the 280 W cap. Host RAM rose ~0.65 GB over the 20 minutes.

**1M context** (`launch/long1m.sh`; `results/ctx1m_general_fp8kv/`, `results/ctx1m_agent_fp8kv/`):
- FP8 KV with 4096-token chunks, 2 sequences and util 0.95 gives a 1,163,231-token pool (DFlash2: 1,152,808).
- Needles (3 codes): 500K 3/3 with 70 s TTFT; 1.04M 3/3 with 174 s (MTP-2) / 164 s (DFlash2).
- agent_stream at 1M: cold 165 s (6,040 tok/s prefill); warm turn 0.45 s / 0.30 s with ~997K prefix-hit tokens.
- Decode at 1M depth: 187 tok/s (MTP-2) / 228 tok/s (DFlash2, acceptance length 3.0). Short-context code decode on the 1M DFlash2 server: 449 tok/s greedy.
- Peak memory 22.45 GB per card. BF16 KV cannot hold 1M on these cards: its pool is 505-651K tokens.

## 8. Failures and dead ends

- vLLM's FP8 draft head (`draft_lm_head_quantization: fp8`) refuses sm_86 (needs SM89+), and dense Marlin has no sm_86 cubin. This is why the int8 Triton head in `patches/draftw8` exists.
- vLLM's CuTe-DSL skinny GEMM: `CONFIG_UNSUPPORTED_ARCH sm_86`.
- NCCL env knobs (channels, buffer size, SHM copy engines, protocols) all stay within ±3%, around 8 GB/s.
- The SM-driven host all-reduce at prefill sizes is 15-20% slower than NCCL; it is kept for messages ≤256 KB only.
- The BF16 checkpoint cannot be served here at all (section 1).
- Harness issues found and fixed: the needle answer budget, and the tool-call parity test being too strict (prose preambles, A/A nondeterminism).
- vLLM's dual-batch overlap (`--enable-dbo`, which has an `all-reduce-overlap` schedule for pure TP) is rejected by the model: `NotImplementedError: Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching`. Prefill compute/communication overlap would need model work (next steps).
- Fused split-K reduction in skinny86 (last CTA sums the partials): bit-exact and about 200 fewer launches per step, but only +1-2% end-to-end. Kept.
- `MNBT=16384`: only a 16K prompt gains (single chunk, 1.82→1.68 s); 64K and 131K are unchanged, and the KV pool shrinks 586K→477K. Kept 8192.
- HC sequence parallel (`--enable-hc-sp`, built into the model): reduce-scatter/all-gather instead of all-reduce, and the hyper-connection work split across ranks. Slower on both axes: decode -15%, prefill -8% (`results/general_hcsp`).
- `pov` with 4 splits instead of 2: no gain (64K 6.90 s both). Prefill is PCIe-bound (see section 5).
- Round 4 (notes/speed-round4.md): local argmax in the MTP draft head (vLLM `use_local_argmax_reduction`, +0.08-0.13 ms/step); host all-gather cap 2 MB for the target logits (no gain); pipelined `pov` with 3/4 parts (slower than 2); moefast's fused GEMM+routing kernel at M=3-4 (+0.1 ms vs two kernels); layer-2 PLE kv_proj (already ~780 GB/s); shared-expert gate fusion (runs under Marlin on the aux stream); a small-M W4 GEMV to replace Marlin (Marlin gate_up is already 600-800 GB/s; Triton prototype 137-172 GB/s).
- Round 5 (notes/speed-round5.md): MTP=3 with the cheaper drafter (worse); LL all-reduce up to 32 KB for the agent's verify all-reduces (no gain); HC prefetch without the delay (the prefetch traffic slowed the all-reduce by as much as it saved); 3/5/0.7 µs delays and 32 CTAs (16 CTAs at 1.5 µs best); local argmax over the trimmed draft vocabulary (slower than gathering the slice logits); 3-part attention split (slower than 2); sorted QSA top-k ids outside `DET=1` (-0.9% at 64K only, NLL 0.98846 vs 0.98589).
- Round 6 (`notes/speed-round6.md`): one launch for all-reduce + norm + HC mix (0.05 ms, rounding change, hang risk on smaller GPUs); one-launch MoE block (slower); `combine_norm` folded into the mix (slower); n-gram lookup drafts (~-3% with the new drafter); `--prefix-match-unit 64` (parallel long chats lose their cache); 48K draft vocabulary (acceptance loss); "cutlass" kernel names (slower).
- Multi-row QSA prefill kernel (`patches/qsamr`, opt-in): 1.4-2.3x on synthetic selections, identical error vs fp64, deterministic, but end to end slightly slower on real prompts (64K cold 6.46 -> 6.52 s): real adjacent-row selections overlap too little to share K/V tiles. notes/qsamr.md.
- Process slips along the way: an unpinned `hf download --include` (fixed), and xet downloads stalling (used `HF_HUB_DISABLE_XET=1`).
- **Machine crash at 17:25 (kernel panic; cause not confirmed).** At 17:23:43, while the benchmark server loaded, the NVIDIA driver failed a host-memory allocation (`NVRM: ... Out of memory [NV_ERR_NO_MEMORY] ... system_mem.c`). That was the only such failure in ~20 server loads that day. The server then served normally for ~2 minutes (MT-Bench, HumanEval, GSM8K finished); the journal stops at 17:25:45 with no panic record and no Xid, MCE or OOM-killer entries. Servers ran one at a time under the GPU lock (the previous one exited at 17:21:56). Each load peaks at ~50 GB of host memory (pinned n-gram table plus staging; 4-5 GB of it goes to swap) on a 59 GB box, so host-memory pressure was the first lead. Update: the panic screen showed `exitcode=0x0000000b`, i.e. "Attempted to kill init" with PID 1 (systemd) killed by SIGSEGV. The OOM killer uses SIGKILL and never targets PID 1, so this points to memory corruption under heavy pinned-memory load (RAM stability, e.g. EXPO/overclock, or a driver bug) more than to plain exhaustion; boot -3 (2026-12-03 21:12) also ended without a clean shutdown. Not resolved; a memtest at the current BIOS settings is the next check. `launch/serve.sh` now refuses, even with `FORCE=1`, to start while another container from the image runs, or when MemAvailable is below 45 GiB (`MIN_HOST_GIB`). Long runs now log memory every 2 s to disk.

## 9. Reproduce

```bash
cd ~/ai/qwen4-35b-3090
launch/general.sh            # or launch/agent.sh / launch/long1m.sh; stock: launch/serve.sh; stop: launch/stop.sh
docker logs -f qwen4-w4a16   # ready in ~60-90 s ("OpenAI server is ready")
scripts/fullsuite.sh mylabel "MTP=2 LOCAL_ARGMAX=1 MNBT=8192 PREFIX_UNIT=64 OVERLAYS=skinny86,hostar_ce,hostll,draftw8,qsa86,w8dense,pov,headscreen,gdn86,hcfuse,moefast,inprep,pleram,ckpt"
python3 scripts/table.py mtp1_bf16kv_ram final7_general final7_agent mylabel
```

Overlays and their stock-file sha256 are in `patches/*/stock.sha256`; diffs are in `patches/*/stock.diff`. Standalone tests: `patches/hostar/test_hostar.py`, `patches/hostar_ce/test_ce.py`, `patches/qsa86/test_qsa86.py`, `patches/skinny86/tune_skinny86.py`.

## 10. Next steps (by expected value)

Round-6 candidate list with verdicts (outside audit checked against traces, first A/B: 48K draft vocab -1.8% step, power split 265/295 W to try): `notes/round6-candidates.md`.

1. **Done in round 7 (`patches/dynk`): a draft length chosen per step.** 4-stream prose on the agent profile went 545 -> 785 tok/s (general: 887). Next: a length per request instead of per batch (needs variable-length kernels).
2. **DFlash2 drafter fine-tune, round 2 only with a different recipe.** The pipeline works end to end on this box (`notes/drafter-finetune-runbook.md` section 8: 2.5M positions generated, dumped, trained and served in ~70 min). Hard-label CE on the target's own outputs lowered the held-out loss 3.36→3.05 but the simulated acceptance only 2.88→2.98, and served acceptance stayed within noise (prose 2.18→2.21, MT-Bench 2.80→2.89, code flat); a 3-epoch run at lr 6e-4 overfit. Left to try: RadixArk's CE+L1 logit loss (needs the final hidden state as a third tap) and several times more data.
3. **Done in round 6 (`QWEN4_GDN_LAZY`, 0.1 ms general / 0.2 ms agent): GDN spec-verify state writes.** `_gdn_mtp_update_kernel` wrote one fp32 state per draft position (1 MB per token per layer per rank) so vLLM can roll back to any accepted length: 0.21 ms/step general, 0.45 ms/step agent. Writing only the step's start state plus per-token k/v/decay/beta and rebuilding the accepted state next step would be bit-identical but changes vLLM's spec-state slot protocol.
4. **Remaining decode launch tax.** Round 6 took most of this list (conv + state + norm in one launch, MoE sum, overlapped logits gather); folding `hc_combine_norm` into hcfuse was slower. What is left is in `notes/speed-round6.md`. The lm_head is done without changing sampling: round 7's `headscreen`.
5. **Prefill on rank 1.** Round 6 shifts part of the hyper-connection rows to GPU 0 (`QWEN4_POV_HCSP_FRAC=0.54`). Before that: with the attention split, rank 1's compute stream is 94.5% busy in a 24K prefill and rank 0 waits for it (GPU 1 runs the same kernels ~6% slower; clocks/thermals not checked). Further prefill gains need compute on rank 1, not more overlap.
6. Calibrated quantization (GPTQ/AutoRound on the experts) instead of RTN, once transformers supports qwen4 calibration; current NLL already matches Qwen's FP8 within noise.
7. `DET=1` is batch-1 bitwise only for prompts within one prefill chunk: three identical 22K-token requests differ at noise level (mean |Δ logprob| 0.001-0.002) in every config, from position 3.8K-11K depending on the overlays (`results/split_quality/rep_*.json`). Not chased yet.
