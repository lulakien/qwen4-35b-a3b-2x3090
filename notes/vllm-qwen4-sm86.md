# Qwen4-35B-A3B on 2x RTX 3090 (sm_86, TP2, PCIe PHB, no P2P) — what actually runs

Image `vllm/vllm-openai@sha256:63a160da…39d286` (tag `qwen4` locally), vLLM `0.1.dev26393+gf247de72b`,
torch 2.14.0+cu132, triton 3.8.0, python 3.14, flashinfer 0.7.6. All `file:line` below are relative to
`ref/vllm-image/` = `/usr/local/lib/python3.14/dist-packages/vllm/` in the container. Model config
`meta/bf16/config.json`: 40 layers = 30 GatedDeltaNet (linear) + 10 QSA (full), hidden 2048, 256 experts /
top-8, moe_inter 512, shared expert 512, hc_count 4 / hc_lowrank 256, MTP 1 layer, PLE at layer 2,
vocab 248320, ngram_size 3, heads_per_ngram 8, ple_embed_dim 2048.

## 1. Per-op implementation on the decode path

| op | what runs on sm_86 | why (selection / guard) |
|---|---|---|
| GDN prefill (chunked delta rule) | Triton/FLA (`vllm.third_party.flash_linear_attention`) | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:346-377`: flashinfer only on cap 9.0/10.x/12.0, cutedsl only 10.x/11.x; sm_86 falls through to `"triton"` |
| GDN decode recurrence | `fused_recurrent_gated_delta_rule_packed_decode` (FLA Triton) `…/qwen_gdn_linear_attn.py:2692`; with MTP verify: `fused_sigmoid_gating_delta_rule_update` (FLA Triton) `…:2210,2257,2363` | pure Triton, no arch gate needed |
| GDN short conv | `causal_conv1d_update` / `causal_conv1d_fn` from `_C` (`model_executor/layers/mamba/ops/causal_conv1d.py:764,1253`); PDL only when `is_arch_support_pdl()` = major≥9 (`platforms/cuda.py:801-809`) | `_C` ships sm_75..sm_120 cubins |
| QSA sparse attention | **always `QWEN4_EXP_QSA_TRITON`** on sm_86 | backend name `models/qwen4_exp/nvidia/qsa.py:393-394`; FlashInfer prefill needs `is_device_capability_family(100)` (`…/ops/qsa_flashinfer.py:29-39`) so prefill is Triton too; the indexer/attention kernels are Triton (`…/ops/qsa.py`, `…/ops/qsa_indexer.py`) |
| QSA KV dtypes allowed | `auto, bfloat16, fp8, fp8_e4m3, nvfp4` (`nvidia/qsa.py:381-388`, rejected otherwise at `445-448`) | bf16 → native; fp8/e4m3 → uint8 cache, Triton dequant; on <sm_89 the kernel byte-decodes with `shf/lop3/prmt` asm (`…/ops/qsa.py:33-63`) because Triton has no fp8e4nv pointer type; `nvfp4` needs cap ≥8.9 **and** head_dim 256 (`nvidia/qsa.py:454-462`) — sm_86 is allowed only by the `(8,9)` lower bound, so a 3090 misses it by one minor |
| QSA cache write | `ops.reshape_and_cache_flash` (bf16), or the fused prepare kernel when `use_fused_qk_norm_rope_gate` (`nvidia/qsa.py:920-926`) | fused writer receives an fp8 pointer → forced off for uint8 caches below sm_89 |
| QSA indexer | one QKV+indexer GEMM (`nvidia/qsa.py:79-130,933-945`), Triton score kernel (`ops/qsa_indexer.py:20-116` decode / `117-234` prefill, drivers at `613-692`), then **`torch.ops._C.persistent_topk`** (`ops/qsa_indexer.py:580-608`) | `cooperative_topk` needs cap ≥ 90 (`:589-592`); flashinfer gvr_2 needs family 100 (`:475-492`) → `persistent_topk` is the sm_86 path; logits are fp32 (bf16 logits would raise: see §2) |
| hyper-connection mix/gate | `hc_gate_mix`, `hc_silu` Triton with `launch_pdl=False` (`nvidia/ops/hc.py:53,64,184-198`), down/up = plain cuBLAS | `_use_hc_down_silu` needs cap ≥90 and the cute-dsl chain is gated to sm100 (`nvidia/hyperconnection.py:125-130,190-205`) / sm90 (`:220-233`); sm_86 takes the `F.linear` + Triton fallback |
| gated residual / low-latency GEMM | **no plan**: cuBLAS | `nvidia/low_latency_gemm.py:433-438` has plans only for (10,3),(10,0),(9,0),(12,1); `apply()` at `:484-494` so every unquantized Linear keeps `UnquantizedLinearMethod` |
| routed experts (W4A16 int4) | **Marlin MoE** (`MarlinExperts`) | compressed-tensors WNA16 → `oracle/int_wna16.py:157-177` priority `[trtllm, MARLIN, BATCHED_MARLIN, TRITON, HUMMING, …]`; the trtllm backend needs capability family 100 (`experts/trtllm_mxint4_moe.py:45-54`), Marlin's device gate is cap ≥ (7,5) (`experts/marlin_moe.py:539-541`) + `check_moe_marlin_supports_config` (`oracle/int_wna16.py:283-300`). `mega_moe` is only for `kernel_config.moe_backend="deep_gemm_mega_moe"` (`config/kernel.py:174`, used at `nvidia/model.py:352-358`) — never with `auto` |
| shared expert | fused **inside** `FusedMoE` (one runner, one final all-reduce) | `model_executor/models/qwen3_next.py:243-262` (`n_shared_experts=1`); the "run outside the MoE" path is TP1-only (`nvidia/model.py:200-215`) |
| router | `GateLinear` replicated [2048→256] + `topk_softmax` (`_C`) | `qwen3_next.py:210-223`, `fused_moe/router/fused_topk_router.py:160-200`; replicated ⇒ no collective, duplicated compute |
| lm_head / sampler | bf16 `ParallelLMHead` (248320×2048, **not** quantized) + `LogitsProcessor`; logits are gathered with **one all-gather per step** | `model_executor/layers/logits_processor.py:91,128-137`; the checkpoint's `modules_to_not_convert` keeps `lm_head` bf16 |
| MTP draft | 1 QSA decoder layer + `fc_embedding`/`fc_hidden` (`gather_output=True` → 2 all-gathers) + the shared lm_head | `models/qwen4_exp/nvidia/mtp.py:180-260,332-435`; `index_share_for_mtp_iteration` allocates a `topk_positions_buffer` (`:226-240`) and sets `skip_topk` on later draft steps so only step 0 runs the indexer top-k while later steps keep writing the indexer cache (`:304-308`, `draft_hf_config.index_share_for_mtp_iteration`) |
| PLE / n-gram (Engram) | table in **pinned host RAM**, rows read over UVA by a Triton byte-copy kernel, prefetched on a side stream | class choice `nvidia/ngram_embedding.py:431-450` (`cpu_offload` → `Qwen4ExpPLEPinnedHostEmbedding`); lookup `common/ngram_embedding.py:290-306` + kernel `:660-691`; prefetch `common/ngram_embedding.py:800-850` (own stream, `@eager_break_during_capture`), join at `:845-877` |
| PLE ids | `ple_ngram_ids` Triton kernel, device-side (`common/ops/ple.py:152`), computed one layer early (`nvidia/model.py:619-624`, applied `:381-400`) | `(ngram_size-1)*heads_per_ngram = 16` rows of head_dim 128 per token ⇒ **2 KB/token from host RAM (fp8) / 4 KB (bf16)**; one ETP all-reduce of `[tokens, 2048]` int8 per step (`common/ngram_embedding.py:172-183`) |
| disk_offload variant | pinned staging buffers + H2D copy per step (`nvidia/host_staged_embedding.py:40-120`, `bind_file_shards`/`_read_rows` at `nvidia/ngram_embedding.py:73-198`) | only used with `--engram-config.disk_offload true`; the default UVA path does **no** H2D copy |
| CUDA graphs | decode is captured (`AttentionCGSupport.UNIFORM_BATCH`, `nvidia/qsa.py:203`) but every QSA layer body and the PLE prefetch are **eager break points** (`compilation/breakable_cudagraph.py:71-80`, applied at `nvidia/qsa.py:993`, `nvidia/ngram_embedding.py:800,845`) | ⇒ 10 QSA eager segments + 1 PLE segment per decode step; the 30 GDN layers and all GEMMs stay inside graph pieces |

## 2. sm_90 / sm_100-only kernels on this path — guard audit (the Inkling "silent garbage" hunt)

`_C` and `_moe_C` are fatbins with **sm_75/80/86/89/90/100/110/120** cubins (`cuobjdump -lelf`), and the
per-arch bodies are real code (e.g. `persistent_topk_kernel<512,4,float>` on sm_86: REG 59 / SHARED 0 vs
REG 32 / SHARED 1 KB on sm_90 — a deliberate arch split, not a stub) — with one exception: **dense Marlin is
not built for sm_86** (see the last row). Findings:

| suspect | status on sm_86 |
|---|---|
| `persistent_topk` bf16 | **cannot run**: `RuntimeError: bfloat16 persistent_topk requires 128 KiB shared memory` (topk.cu:38) — sm_86 has 100 KB. Clean error, and the Qwen4 indexer feeds **fp32**, so it is never hit. Verified exact (set of 512/512 ids, correct −1 padding, no out-of-range) at k=512 with widths 2048/8192/65536 and ragged row lengths |
| `persistent_topk` output order | returns the selected ids in **ascending id order**, not score order. Safe: `qsa_selected_tokens` (`ops/qsa_indexer.py:248-277`) treats the row as a set of blocks |
| `cooperative_topk` (`_C`) | gated to cap ≥ 90 in Python (`ops/qsa_indexer.py:589-592`) — never selected |
| flashinfer gvr_2 top-k | gated to capability family 100 (`ops/qsa_indexer.py:475-492`); explicit request raises |
| `_deepselect_C.abi3.so` | **sm_100-only fatbin** (cuobjdump: only `sm_100` cubins). Reached only via `sparse_indexer_topk_backend="deep_select"`, which Qwen4 rejects by whitelist (`ops/qsa_indexer.py:471` + `nvidia/qsa_indexer.py:128-137`) |
| `_flashkda_C.abi3.so` | **sm_90a/sm_100/sm_120 only**. Kimi KDA path; Qwen4 uses FLA Triton — not imported |
| QSA nvfp4 kernels (`ops/qsa_nvfp4.py`, `ops/qsa_fp8.py`) | gated by `is_device_capability_family(100)` / cap ≥ (8,9) (`ops/qsa_fp8.py:28-30,378`; `nvidia/qsa.py:454-462`); with bf16 KV they are never built |
| `qwen4_exp_hc_down_silu` / `hc_up_gate_mix` (tcgen05) | require `is_device_capability_family(100)` and `hasattr(torch.ops._C, …)` (`ops/hc.py:210-218,330-338`, `nvidia/hyperconnection.py:125-130,223-233`) |
| cute-dsl `_hc_down_silu*`, `hc_up_gate_mix_small_m` | `has_device_capability(90)` at `ops/hc.py:324,334`, `ops/cute_dsl/hc_down_silu.py:213`; imports only under sm90/sm100 (`nvidia/hyperconnection.py:162-171`) |
| `tl.extra.cuda.gdc_wait()/gdc_launch_dependents()` in Qwen4 Triton kernels (`common/ops/ple.py:48,107,210,237,321,425`, `common/qsa_indexer.py:237,375,394`, `nvidia/ops/hc.py:53,64`) | always behind `if launch_pdl:` with `launch_pdl: tl.constexpr` = `is_arch_support_pdl()` (False on sm_86) ⇒ the PTX is pruned before codegen, no sm_90 PTX reaches ptxas |
| FlashInfer / FlashAttention-3, TMA/wgmma paths | `is_flashinfer_qsa_supported` false on sm_86; GDN flashinfer/cutedsl false; the MoE trtllm backend needs capability family 100 (`experts/trtllm_mxint4_moe.py:45-54`) |
| dense `marlin_gemm` / `awq_marlin_repack` / `gptq_marlin_repack` (`_C`) | registered as ops but **no sm_86 kernel image** (cuobjdump -res-usage: 485 marlin kernels for sm_80, 255 for sm_90, **0** for sm_86). Not on the Qwen4 path today (only the routed experts are quantized, and those run `_moe_C`'s own `moe_wna16_gemm_kernel`, which *does* have an sm_86 build). If ever used it fails loudly (`cudaErrorNoKernelImageForDevice`), not silently |
| `_flashmla_C`, `_flashmla_extension_C`, `aiter`, MNNVL/symm-mem collectives | DeepSeek/ROCm/Blackwell paths, not reached by this model |

Net: **no unguarded sm_90+/sm_100 kernel found on the Qwen4 decode/prefill path** in this image — unlike the
Inkling image, where `moe_align`/`vocab-parallel embedding`/`conv_mix` were silently sm_100-only. The two
places to re-check after any image bump: the `deep_select` whitelist and the fp32-only `persistent_topk`
(top-k dtype is chosen by the caller, not by the op).

## 3. TP collectives

Per decoder layer, TP2, no sequence parallelism (`--use-sequence-parallel-moe` off, `hc` SP off):

* attention: `qkv_proj`/`in_proj_*` are column-parallel (no collective), `o_proj`/`out_proj` are
  `RowParallelLinear(reduce_results=True)` ⇒ **1 all-reduce** (`nvidia/qsa.py:813-820`,
  `qwen_gdn_linear_attn.py:863-869,1400-1402`);
* MoE: `skip_final_all_reduce = not reduce_results …` = False ⇒ the runner reduces routed+shared partial
  sums ⇒ **1 all-reduce** (`fused_moe/layer.py:258-264`).

So per target forward: **40 layers × 2 = 80 all-reduces**, plus the PLE ETP all-reduce
(`common/ngram_embedding.py:172-183`, int8 when the table is fp8) = **81**, plus **1 logits all-gather**
(`logits_processor.py:128-137`). With MTP k=1 add one draft forward: 2 all-reduces + 2 all-gathers
(`fc_embedding`, `fc_hidden`) + 1 logits all-gather ⇒ **83 all-reduces + 3 all-gathers per decode step**
at batch 1 (k=3 → 83 AR, 5 AG; each draft step adds 2 AR + 2 AG).

Sizes (hidden 2048 bf16 = 4 KB/row):

| tensors | 1 token | 2 tokens | 4 tokens | 8 tokens | 8192-token prefill |
|---|---|---|---|---|---|
| each row-parallel/MoE AR | 4 KB | 8 KB | 16 KB | 32 KB | 32 MB |
| PLE ETP AR (int8) | 2 KB | 4 KB | 8 KB | 16 KB | 16 MB |
| logits AG (124160 B/row/rank) | 248 KB | 497 KB | 993 KB | 1.99 MB | 248 KB/seq (last token only); with `prompt_logprobs` every prompt row is a logit row ⇒ 2.03 GB/rank for an 8192-token chunk |
| **per decode step (k=1, batch 1)** | 83 × 4–8 KB + 2 × 248–497 KB ≈ **1.4 MB** | | | | |

Who decides (all in `distributed/`):
`GroupCoordinator.all_reduce` → `torch.ops.vllm.all_reduce` (CUDA `use_custom_op_collectives()` is True,
`platforms/cuda.py:765-767`) → `CudaCommunicator.all_reduce`
(`device_communicators/cuda_communicator.py:449-537`), dispatch order
fi_pcie_ipc → NCCL-symm → quick-reduce → fi → aiter → `ca_comm` (custom AR) → symm-mem → **pynccl**.
On this box everything before pynccl is empty: custom AR is constructed but `disabled` because
`_can_p2p()` fails (`custom_all_reduce.py:286-300,511-526`) and `CUSTOM_ALL_REDUCE_MAX_SIZES` has no `"8.6"`
key (`all_reduce_utils.py:28-56`); NCCL symm-mem needs world ≥4 (`all_reduce_utils.py:107-120`);
flashinfer/aiter are not applicable. ⇒ **every TP collective is NCCL via pynccl**, in and out of graphs.
all-gather goes through the same object (`cuda_communicator.py:556-580`, symm-mem only when
`should_nccl_symm_mem_ag_rs()`, world≥4).

`--disable-custom-all-reduce` sets `_ENABLE_CUSTOM_ALL_REDUCE=False` (`parallel_state.py:1783-1788`,
`v1/worker/gpu_worker.py:1952`), so `CustomAllreduce.__init__` is skipped entirely
(`cuda_communicator.py:158-175`): no P2P probe, no IPC/meta buffers, no "disabled because…" warnings.
**Dispatch is unchanged here** (ca_comm would have been disabled anyway); the flag only shortens startup
and removes dead IPC state. Keep it.

## 4. Engram (PLE) knobs — `config/engram.py`

| knob | meaning on our box (1 node, TP2, 59 GB RAM, 43 GB in page cache) |
|---|---|
| `cpu_offload` (default **true**) | table in pinned host RAM, looked up via UVA. Real size: 16 heads × ~10 M rows × 128 dims = 160 M rows → **20.5 GB fp8, 41 GB bf16**; ETP=TP=2 splits it → ~10.2 GB host RAM per rank (fp8). This is the intended config |
| `disk_offload` (false) | rows read from the checkpoint files per step into pinned staging + H2D (`host_staged_embedding.py:40-120`), table never resident. Saves 20 GB RAM, costs a file read + copy per step; Qwen4Exp-on-CUDA only (`engram.py:170-176`) |
| `embedding_across_dp` (false) | shard over TP×DP instead of per-DP replica; irrelevant at DP=1 |
| `dp_shared_memory` | one `/dev/shm`- or FABRIC-backed copy of each shard shared by co-located DP replicas; auto-on only for DP>1 (`engram.py:186-200`); irrelevant at DP=1 |
| `use_thp` (false) | transparent huge pages for the private table; needs `cpu_offload` and no `dp_shared_memory`. Prefault cost at startup, fewer TLB misses on the random 2 KB reads — worth one A/B |
| `peer_group_size` / `_transport` / `_store` / `_fetch` / `_rdma_inflight` / `_thp_dir` | split tables across engines over NVLink/RDMA. **Unusable**: requires SM89+, TP=1, PP=1 (`engram.py:229-249`) and no NVLink here |
| `compile_factors` | only `peer_group_store`/`_rdma_inflight` are excluded from the compile hash (`:251-257`) — changing `cpu_offload`/`disk_offload` recompiles |

Practical: keep `cpu_offload=true` (default) with an FP8 table; `disk_offload` is the fallback if the 20.5 GB
of pinned RAM competes with page cache. `VLLM_DISABLE_SHARED_EXPERTS_STREAM` and the PLE side stream are
separate env knobs, not Engram config.

## 5. Likely sm_86 bottlenecks (in the order I would profile)

1. **LM head weight traffic**: 248320/TP2 = 124160 × 2048 bf16 = **508 MB per rank per logits pass**, twice
   per step with MTP (target verify + draft). ≈0.54 ms each at 936 GB/s — the single largest fixed cost at
   batch 1, and it is a pure weight read. Fix: an int8/W8 (or Triton WNA16) `lm_head` — **not** AWQ/GPTQ-Marlin,
   which has no sm_86 kernel here — and/or not re-running the head for the draft pass.
2. **83 NCCL all-reduces per step** at ~13 µs each ≈ 1.1 ms (measured, §6). hostar cuts ~0.3 ms of that.
3. **No skinny-GEMM plans for sm_86** (`low_latency_gemm.py:433-438`), so the HC up/down projections
   (`[T,256]×[256,8192]` ×2 per layer), `in_proj_ba` (`[T,2048]×[2048,48]`) and `o_proj` all run cuBLAS at
   M=1–8: 160+ launches per step whose cost is launch + weight-read, not FLOPs.
4. **No PDL on sm_86** (`platforms/cuda.py:801-809`): the whole Qwen4 HC chain was designed around
   `gdc_wait`/`griddepcontrol` overlap; every kernel here pays a full launch/teardown instead.
5. **Tuning tables miss sm_86**: QSA picks the *default* table tuned on GB300 (`ops/qsa.py:664-700`; only
   sm_120/90/100 get their own, and the `_is_sm80` special case at `:700-703` applies to fp8 byte-decode
   only). A one-off autotune at (rows=batch, width=cdiv(maxlen/16)*4) is worth a few % on the 10 QSA layers.
6. **GDN fp32 recurrent state** (`mamba_ssm_dtype: float32`): 16 v-heads × 128 × 128 × 4 B = 1 MB per layer
   per sequence, read+written every step ⇒ 30 MB/step/rank ≈ 32 µs, plus fp32 conversions.
7. **Eager graph breaks**: 10 QSA segments + 1 PLE segment per step (`eager_break_during_capture`), so 11
   Python-level segment replays and their dispatch cost land on the critical path.
8. **Per-step host work**: QSA metadata build (`split_decodes_and_prefills`, block-table update,
   `positions_buffer.copy_`), Mamba metadata, `_gather_dp_ids` (a no-op at DP=1), PLE prefetch bookkeeping,
   and 83 Python collective calls.
9. Prefix-cache/KV: QSA page size = 16 with `indexer_compress_ratio 4` ⇒ 4 compressed columns per page;
   decode logits width = `cdiv(max_model_len,16)*4` = 65536 at 262144 — that is why `persistent_topk` sees
   a 65536-wide fp32 row per token.

## 6. Host-memory all-reduce / all-gather overlay (`patches/hostar/`)

`cuda_communicator.py` = the image's own file + small env-gated hunks (`VLLM_HOST_ALLREDUCE=1`; default off =
byte-identical stock behaviour), `hostar.py` = the Inkling mapped-pinned-host kernel (adds a float32 add
specialization), mounted at `/hostar`; `/dev/shm` file is created by rank 0, mmapped + `cudaHostRegister`ed
by both ranks, then unlinked — so `--ipc=host --shm-size 16g` only needs ~1.5 MB of `/dev/shm` per
collective. Slots are double-buffered by sequence parity and the counters live in device memory ⇒ CUDA-graph
safe; above the cap (256 KB AR / 512 KB AG, `VLLM_HOST_ALLREDUCE_MAX_BYTES`, `VLLM_HOST_ALLGATHER_MAX_BYTES`)
it falls back to NCCL. Stock sha256 of the patched file:
`f6e3f9c0fa2c4d63179feb8f6e5a606fd77306d7080dbe986cc23f8daffb46a2` (`patches/hostar/stock.sha256`).

`patches/hostar/test_hostar.py`, 2 processes + NCCL PG on GPUs 0/1 (`NCCL_P2P_DISABLE=1`, `--ipc=host`),
median of 1000 iterations, **both measured inside a captured CUDA graph** (as vLLM runs the step):

| case (per rank) | NCCL graph | hostar graph | bit-exact |
|---|---|---|---|
| AR bf16 1×2048 (4 KB) | 13.09 µs | **9.22 µs** | PASS eager + graph |
| AR bf16 2×2048 (8 KB) | 13.31 µs | **10.24 µs** | PASS |
| AR bf16 3×2048 (12 KB) | 14.34 µs | **11.26 µs** | PASS |
| AR bf16 4×2048 (16 KB) | 14.34 µs | **11.26 µs** | PASS |
| AR bf16 8×2048 (32 KB) | 18.43 µs | **13.50 µs** | PASS |
| AR bf16 16×2048 (64 KB) | 24.58 µs | **18.43 µs** | PASS |
| AR fp32 1×2048 (8 KB) | 12.29 µs | **9.22 µs** | PASS |
| AR fp32 4×2048 (32 KB) | 18.43 µs | **13.31 µs** | PASS |
| AG 1×124160 bf16 (logits, 248 KB) | 74.75 µs | **47.10 µs** | PASS (+ graph) |
| AG 2×124160 bf16 (496 KB) | 110.59 µs | **92.16 µs** | PASS (+ graph) |
| AG 1×1024 bf16 (MTP fc, 2 KB) | 15.36 µs | **9.22 µs** | PASS (+ graph) |
| AG 8×124160 bf16 (1.98 MB) | — | falls back to NCCL, as designed | PASS |

Every case is `torch.equal` against `torch.distributed` (NCCL), including 3 replays per graph, the alternate
double-buffer parity slot, and a captured *allocating* `all_reduce` call.  The patched glue itself (`_init_host_collective`: build → MIN-flag fallback → name broadcast →
create_shm → construct → unlink) was also run directly against the mounted file in the image: both ranks get a
`HostAllReduce`, `/dev/shm` is left clean, and its output is bit-exact vs an fp32-add-then-round reference. Expected step saving at batch 1:
≈83 × 3–4 µs + logits AG ≈ **0.3–0.35 ms/step** (~4% of a 7–8 ms step). That is less than the 1.5 ms the
Inkling recipe saw because this image's two-rank NCCL AR is already 13 µs at these sizes (Inkling's was 31 µs);
the big lever here remains the prefill AR (32 MB per layer ⇒ 80 × 32 MB per 8192-token chunk, all NCCL).
