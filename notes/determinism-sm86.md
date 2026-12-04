# Run-to-run determinism of the Qwen4-35B-A3B (W4A16, TP2) forward on sm_86

Image `vllm/vllm-openai@sha256:63a160da…39d286` (vLLM `0.1.dev26393+gf247de72b`, torch 2.14.0+cu132,
triton 3.8.0), 2× RTX 3090, TP=2, per-rank view for the kernel tests (GPU1, shared lock,
`patches/determinism/run_sm86.sh`). Everything below is measured on **this** image; the kernel
inventory is the one in `notes/vllm-qwen4-sm86.md` §1.

## 1. Method

* `patches/determinism/test_ops.py` — every op is called **N=20 times on identical inputs** (shapes
  from `meta/bf16/config.json`: hidden 2048, 256 experts/top-8, moe_inter 512, head_dim 256, GDN
  16×128/32×128, indexer 4×128, PLE 8 heads × 2048, prefill T=1024, decode T=1–3), with the image's
  own wrappers (`fused_marlin_moe`, `chunk_gated_delta_rule`, `qsa_select_paged_*`,
  `qsa_sparse_paged_attention`, `hc_*`, `ple_ngram_ids`, `_C`/`_moe_C` ops). `torch.equal` +
  `max|Δ|` (NaN-aware) + median time; `--profile` records the actual CUDA kernels; `--perturb` (not used
  here) overlaps a busy side stream; `--dump`/`compare_dumps.py` A/B two processes.
* `patches/determinism/scan_atomics.py` — full sm_86 SASS of `_C_stable_libtorch.abi3.so` and
  `_moe_C_stable_libtorch.abi3.so`: **no `ATOM*`/`RED*` instruction with `.F32`/`.F64` exists**
  (147 + 33 kernels use atomics, all integer: CAS locks, POPC counters, ADD.S32/64, MIN/MAX.S32).
  Also `tl.atomic_*`: none in FLA, QSA, hc or PLE; the only ones in the package are in
  `fused_moe/deep_gemm_utils.py` and `eplb_triton.py` (both unused here) and an idempotent
  `tl.atomic_max` in a quantisation helper (unused for W4A16).
* Results: `patches/determinism/results/{dense,moe,gdn,qsa,ple,sampler,shape}.jsonl`; SASS scan:
  `patches/determinism/atomics_sm86.json`.
* `patches/determinism/dbg2.py` — the id-order sensitivity probe and the sort fix (top-k → attention
  chain, sorted vs unsorted). `patches/determinism/autotune_ab.sh` + `compare_dumps.py` — two-process
  A/B for the cross-restart autotune question, if it ever needs to be measured.

## 2. Static pass over the Qwen4 path (§1 of `vllm-qwen4-sm86.md`)

| suspect | what actually runs on sm_86 | order-dependence mechanism | verdict |
|---|---|---|---|
| GDN prefill (chunked delta rule) | FLA Triton `chunk_gated_delta_rule` (chunk 64) | no atomics; but `chunk_o` (`BK,BV in [32,64]`, 72 configs) and `chunk_scaled_dot_kkt` (`BK in [32,64,128]`, 27) are `@triton.autotune`d and **the config is picked by wall-clock timing at startup**; `BK` changes the fp32 dot accumulation | deterministic at fixed config; **cross-restart** numerics can differ |
| GDN decode recurrence | FLA Triton `fused_recurrent_gated_delta_rule_packed_decode` | one program per (V-block, head, seq), sequential over tokens, no atomics | deterministic |
| GDN short conv | `_C` `causal_conv1d_update` | one thread per channel, 4-tap loop | deterministic (no atomics in SASS) |
| QSA indexer score | Triton MQA paged kernels | fixed grid/config selection from `rows*num_kv_heads` | deterministic |
| QSA indexer top-k (decode rows ≤ 64 and each prefill chunk) | **`torch.ops._C.persistent_topk`** (`cooperative_topk` needs cap ≥ 9.0) | the kernel emits the selected **set** in thread-block completion order: measured not ascending and different on every call, while the sorted set is exact | **nondeterministic (order only)** — see §3 |
| QSA sparse attention | Triton `_qsa_sparse_paged_gqa_splitk_kernel` + `_qsa_merge_splitk_kernel` (split-K for decode, single pass for prefill) | accumulates the selected blocks **in the order of `block_indices`**; `num_splits`/`num_warps` are keyed on `rows*num_kv_heads` | deterministic for a fixed id list; **sensitive to the id order** (§3) |
| hc mix/gate/silu | Triton `hc_gate_mix`/`hc_silu`, `launch_pdl=False` | block reduction over 256/2048 lanes, no atomics | deterministic |
| routed MoE (W4A16) | `_moe_C` **`marlin_moe_wna16::Marlin<…>`** (+ `moe_align_block_size_kernel`, `count_and_sort_expert_tokens_kernel`, `moe_sum_vec_kernel`/`reduce_kernel`) | `use_atomic_add=False`, fp32 reduce; sm_86 SASS has **no float atomics**; lock-based split reduce sums a fixed index set | deterministic |
| `moe_align_block_size` | `_moe_C` | per-expert slot index from a global `atomicAdd` → the order of tokens **inside** an expert block follows block scheduling | **nondeterministic order, value-inert** (sorted output identical; Marlin output bitwise identical at M=1024) |
| `moe_sum` / router `topk_softmax` | `_moe_C` | per-token loop over top-k; `topkGating` | deterministic |
| dense GEMMs (lm_head, qkv, o_proj, hc down/up, shared expert) | cuBLAS SGEMM/GEMMEx via `F.linear` | cuBLAS algorithm per (shape,dtype); no split-K atomics observed for these shapes | deterministic at fixed shape; **1 bf16 ulp change with M** (§4) |
| PLE / Engram | Triton `ple_ngram_ids`, UVA byte-copy from pinned host RAM, ETP all-reduce | fixed per-row gather, `wait_stream` joins the prefetch stream | deterministic |
| sampler (temp 0) | `argmax` / `topkGating` | — | deterministic, exact ties → lowest index |
| TP collectives | pynccl `ncclAllReduce` / all-gather (no custom AR on sm_86) | NCCL fixes algo/proto/channels for a communicator+size at init; each element is summed in a fixed order | deterministic per message size (not re-measured on 2 ranks here); **size-dependent** |
| CUDA graphs / eager breaks | 10 QSA + 1 PLE eager segments per step | same kernels, same shapes | no effect on values |

## 3. Measured: identical inputs, 20 repetitions

`det` = `torch.equal` over all 20 outputs; cost = median per call on GPU1 (loaded with another
container's server, so absolute times are upper bounds).

| op (case) | det? | max \|Δ\| | cause | switch | cost |
|---|---|---|---|---|---|
| `linear` qkv/o/hc-down/shared, M=1, 8, 1024 (`F.linear`, bf16) | **yes** | 0 | cuBLAS picks one algo per shape | none | 0 |
| Marlin MoE M=1 / M=3 / M=1024 (256 experts, top-8, K=2048, N=512, uint4b8) | **yes** | 0 | no float atomics; `use_atomic_add=False` | none | 0 (0.074 / 0.082 / 0.905 ms) |
| `moe_sum` M=1 / M=1024 | **yes** | 0 | — | none | 0 (0.006 / 0.050 ms) |
| router `topk_softmax` M=1 / M=1024 | **yes** | 0 | — | none | 0 (0.008 / 0.009 ms) |
| `moe_align_block_size` M=1 | yes | 0 | — | none | 0 |
| `moe_align_block_size` M=1024 | **no (order)** | 120 797 ids differ of 155 648 | global-`atomicAdd` slot allocation → block-completion order | none needed: the *sorted* output is bitwise identical, and Marlin MoE output stays bitwise identical at M=1024 | 0 |
| GDN decode `fused_recurrent…packed_decode` B=1 / B=3 | **yes** | 0 | — | none | 0 (0.045 / 0.056 ms) |
| GDN prefill `chunk_gated_delta_rule` T=1024 (1 seq, fp32 state) | **yes** | 0 | — | pin autotune config only if cross-restart equality is needed | 0 (0.246 ms) |
| `causal_conv1d_update` B=1 / B=3 | **yes** | 0 | — | none | 0 (0.027 / 0.024 ms) |
| `qsa_select_paged_prefill` T=1024 (score + persistent_topk) | **yes** | 0 | — | none | 0 (0.037 ms) |
| `qsa_select_paged_decode` rows=2, 64 visible blocks (64 of 512 slots selected) | **yes** | 0 | trivial order: every visible block is selected, so the row is the whole set | none | 0 (0.028 ms) |
| **`torch.ops._C.persistent_topk`** (decode indexer, rows=2; also the prefill chunk top-k) fp32 k=512 over 32 768 cols | **no (order)** | ids permuted on every call: 18 437/19 456 slots differ; the per-row *set* is exact (sorted ids bitwise identical over 6 repeats) | the returned order follows block completion, not the ids (the set is exact) | `VLLM_QSA_TOPK_SORT=1` + `patches/determinism/qsa_indexer.py` overlay (sort each row after the top-k) | **0.025 ms** at rows=2, 0.077 ms at 1024, 0.241 ms at 4096 (int32 sort) |
| same op, ids sorted per row (the overlay's operation) | **yes** | 0 | canonical order is a pure function of the set | this *is* the switch | +0.0245 ms at rows=2 (0.0113 → 0.0358 ms) |
| QSA sparse attention, prefill T=1024, fixed ids | **yes** | 0 | single pass, one program per (row, head) | — | 0 (0.685 ms) |
| QSA sparse attention, decode T=2, fixed ids (=split-K + merge) | **yes** | 0 | fixed `num_splits` | — | 0 (0.044 ms) |
| QSA attention with the **same id set in a different order** (`dbg2.py`, valid page table, unique ids) | **no** | decode max\|Δ\| 2.44e-1, 8 181/8 192 elements differ; prefill max\|Δ\| 3.49e-1, 4.19M/4.19M differ | the kernel strides tiles by `split_id` over the *positions* of the `indices` row (`for tile in range(split_id, tile_end, NUM_SPLITS)`), so the list order chooses the per-split partition and the online-softmax rescaling path | same sort overlay (canonical order) | 0 extra |
| `hc_gate_mix` / `hc_silu` T=2, T=1024 | **yes** | 0 | — | none | 0 (0.013–0.05 ms) |
| `ple_ngram_ids` T=1024 | **yes** | 0 | — | none | 0 (0.018 ms) |
| PLE UVA gather 16 384 rows × 128 B from pinned host | **yes** | 0 | — | none | 0 (0.163 ms) |
| `argmax` f32/bf16 over 124 160, incl. exact ties | **yes** | 0 | — | none | 0 (0.032 ms) |

Full top-k → attention chain (decode, 2 rows): unsorted ids → `equal=False`, max\|Δ\| 1.0e-1
(4.9e-2 in a second probe); ids sorted after the top-k → **`equal=True`, max\|Δ\| 0** (6 repeats).
That is the whole fix for the decode path. The size of the effect is consistent with the end-to-end
A/A floor: one QSA layer's attention output moves by up to ~0.2 on O(1) values, there are 10 QSA
layers, and `REPORT.md` §7 measures 0.026 mean / 0.42 p99 |Δlogprob| between two identical requests.

## 4. Shape dependence (why "identical request" is not enough)

| case | row 0 comparison | result |
|---|---|---|
| `linear` M=1 vs M=3 | same row 0 | differ, max\|Δ\| 0.5–1.0 on \|x\|≈45 (1 bf16 ulp; cuBLAS uses a GEMV/other tile) |
| Marlin MoE M=1 vs M=3 | same row 0 | differ (synthetic weights with scale ~1 put the bf16 intermediates at ~1e7, so the ulp is large; the per-M repeatability is bitwise) |
| QSA decode attention rows=1 vs rows=20 | same rows 0 | differ, max\|Δ\| 0.98e-3–1.95e-3 over two runs (1 bf16 ulp; `num_splits`/`num_warps` bucket changed) |
| GDN prefill T=512 vs T=1024 | first 512 tokens | **bitwise identical** (chunk size is fixed at 64) |

So a repeat of the same request is bitwise identical only if the scheduler hands the model the same
shapes and metadata: same chunk boundaries, same batch composition (spec-decode verify length!), no
prefix-cache hit that shortens the prompt, same graph bucket.

## 5. Switches and their cost

1. **QSA indexer order — the one numerically relevant nondeterminism found.**
   `patches/determinism/qsa_indexer.py` (image file + 10 lines incl. comments, `stock.sha256`
   `797514a2…15a69d6`) sorts each `block_indices` row after `persistent_topk` when
   `VLLM_QSA_TOPK_SORT=1`; default off is stock, byte for byte. Mount per
   `patches/determinism/mounts.txt`. Cost: 0.025 ms per decode step (rows=2), 0.077 ms at
   rows=1024, 0.241 ms at rows=4096 — i.e. ~0.03% of a 7–8 ms decode step, ≤0.3% of a prefill
   chunk. Sorting is required because the attention kernel consumes the list in order; sorting
   the ids makes the *set* → *order* mapping a pure function. It also restores the "valid entries
   first" invariant that `tile_end = cdiv(min(valid_count, TOPK), BLOCK_N)` relies on: `valid_count`
   comes from the query position, not from scanning for -1, so with the stock order a -1 inside the
   first `valid_count` columns would silently drop a block (descending sort puts every -1 last).
2. **cuBLAS**: `CUBLAS_WORKSPACE_CONFIG=:4096:8` (what `override_envs_for_invariance()` sets).
   Cost measured: 0 (the 20× repeats are already bitwise identical without it; the env var only
   removes the theoretical workspace/algorithm dependence). Keep it for belt and braces.
3. **NCCL**: `NCCL_LAUNCH_MODE=GROUP`, `NCCL_PROTO=Simple`, `NCCL_ALGO='ring,tree;allreduce:tree'`,
   `NCCL_MIN_NCHANNELS=1`, `NCCL_MAX_NCHANNELS=1`, `NCCL_NTHREADS=1` (verbatim from
   `model_executor/determinism/batch_invariant.py:override_envs_for_invariance`). Cost not
   measured here (needs 2 ranks); for the 4–8 KB all-reduces on this box the pinned config is the
   same ring/simple path NCCL already picks (13 µs, `notes/vllm-qwen4-sm86.md` §6), so ≈0.
4. **Triton autotune (prefill, cross-restart only)**: `chunk_o` autotunes `BK,BV in [32,64]` (72 configs) and
   `chunk_scaled_dot_kkt` autotunes `BK in [32,64,128]` (27 configs), at init, from wall-clock timing (`_warmup_prefill_kernels`,
   T=64 dummy). `BK` changes the fp32 accumulation order, so two server starts can produce different
   prefill bits. To pin it, replace the `@triton.autotune` decorator with the single startup-chosen
   `triton.Config` (one-line overlay in `third_party/flash_linear_attention/ops/chunk_{o,scaled_dot_kkt}.py`).
   Cost: at most the autotune spread for prefill (~0 if the same config stays fastest); not measured.
5. **`VLLM_BATCH_INVARIANT=1`** still aborts (`VLLM batch_invariant mode is not supported for
   GDN_ATTN`, `v1/attention/selector.py:250`). The matmul part is already implemented for sm_80:
   `enable_batch_invariant_mode()` installs the Triton persistent matmul overrides on
   `is_device_capability_family(80)` precisely because "neither cuBLASLt on SM80 … can be made batch
   invariant". What blocks it is only `supports_batch_invariance()` returning the default False for
   `GDNAttentionBackend` and the QSA backend. Patching those to True would additionally require
   pinning QSA's `_select_config` (it is keyed on `rows*num_kv_heads`) and dropping GDN's autotune;
   that is the "bitwise for any batch" route, not needed for batch-1 repeats.

## 6. Recommendation (bitwise-repeatable batch-1 outputs)

> **Read §7 first if you care about same-server A/A.** The sort overlay below is correct for *long*
> contexts (>32.8K tokens, where the indexer actually selects); it is provably inert for the
> logprob_ref corpus, and the end-to-end floor survives on stock code with the overlay off.

Feasible, and nothing on the numeric path needs a kernel rewrite. In order:

1. Use the sort overlay: `VLLM_QSA_TOPK_SORT=1` + the one-file mount from
   `patches/determinism/mounts.txt`. This removes the only run-to-run *value* nondeterminism found
   (decode indexer order → split-K attention accumulation order). Measured effect: the decode
   top-k→attention chain goes from `equal=False` (max|Δ| 4.9e-2 in the probe) to **bitwise
   identical** over 6 repeats.
2. Export `CUBLAS_WORKSPACE_CONFIG=:4096:8` and the NCCL pins of §5.3. Cost ≈0.
3. Keep the shapes fixed between the two runs: `--no-enable-prefix-caching`, a fixed
   `--max-num-batched-tokens`, one request in flight, and no change in the spec-decode length.
   With prefix caching on, run 2 reuses the prompt prefix: fewer computed tokens (different
   shapes → §4) and `prompt_logprobs` only cover the newly computed positions
   (`v1/worker/gpu/sample/prompt_logprob.py:120-230`), so a naive per-index A/A comparison is also
   comparing different token positions. This alone can produce a non-zero A/A "noise floor" that
   has nothing to do with kernels.
4. If prefill must also match across **server restarts**, pin the two FLA autotune configs (§5.4).
5. Greedy decoding is a pure function of the logits (`argmax`, ties → lowest index, 20/20
   identical), so with 1–3 the token stream is reproducible. The two scheduling-dependent orderings
   left are `moe_align_block_size` (value-inert: the sorted ids and the Marlin output are bitwise
   identical) and `persistent_topk` (not value-inert: it reorders the attention's split-K
   partition), which is exactly why the sort overlay is needed.

Not the cause, for the record: Marlin MoE's `use_atomic_add` (False, and sm_86 SASS has no float
atomics at all), `moe_sum`/`moe_align` value ordering, the FLA GDN decode/prefill kernels, the PLE
UVA gather and its prefetch stream, cuBLAS at a fixed shape, and the sampler. The one exception is
the `persistent_topk` → QSA-attention order coupling, which is the only op-level nondeterminism
found and is large enough to explain the observed A/A floor on its own [INFERENCE: not measured
end-to-end here; the engine was not started]. If prompt-logprob A/A on one
server still differs after 1–3, the next step is to dump `num_scheduled_tokens` and
`block_indices` per prefill step for both runs: that distinguishes a shape/batching difference from
a kernel difference directly.

## 7. End-to-end check (A/A on a live server)

### 7.1 The sort overlay cannot help this corpus — it selects nothing

Main's A/A (`OVERLAYS=skinny86,hostar_ce,draftw8,qsa86,w8dense,pov,determinism`, prefix caching
off): mean |Δlogprob| 0.0276, p99 0.449, top-1 98.65% (0.0241 with PC on, 0.026 stock).
`VLLM_QSA_TOPK_SORT=1` was live — `results/general_det_nopc/server.log` has
`Unknown vLLM environment variable detected: VLLM_QSA_TOPK_SORT`, and importing the mounted module
inside the image gives `_SORT_TOPK_IDS=True` with `__file__` = the mounted path.

But `_topk` selects `block_topk = token_topk/compress_ratio = 512` compressed blocks while the
visible-block count is `ceil(len/64)`: 3 blocks for the 166-token text, 52 for the 3327-token one.
Every `bench/logprob_ref.py` text is < 32.8K tokens, so **all visible blocks are selected** and the
"top-k" is the whole set in ascending order — there is no ordering to pin. Measured: with 64 visible
blocks the op returns ids 0..63 and is bitwise identical over 20 calls; with `k = 512 > width` (the
real short-prompt shape, width 2..7) also identical. The `persistent_topk` order bug of §3 only
exists when the selection is *partial*, i.e. past ~32.8K tokens.

### 7.2 The floor is stock vLLM, not the overlays

`patches/determinism/aa_probe.py` sends every text twice with a fresh `cache_salt` per pass (no
prefix-cache hits, so returned positions cannot shift); `aa_profile.py` diffs the passes.
Server: **`OVERLAYS=determinism` only** (stock + the inert sort), `--no-enable-prefix-caching`,
MTP=2, MNBT=8192, one request at a time, 4212 tokens:

| text | n | mean \|Δ\| | signed | p50 | p90 | p99 | max | exact |
|---|---|---|---|---|---|---|---|---|
| prose | 166 | 0.1129 | +0.006 | 0.056 | 0.275 | 0.889 | 0.967 | 0% |
| code | 193 | 0.0107 | -0.005 | 0.0001 | 0.026 | 0.166 | 0.235 | 0% |
| math | 201 | 0.0335 | +0.008 | 0.002 | 0.091 | 0.388 | 0.801 | 0% |
| news | 93 | 0.0885 | -0.001 | 0.046 | 0.238 | 0.408 | 0.412 | 0% |
| json | 168 | 0.0620 | +0.012 | 0.007 | 0.168 | 0.598 | 1.119 | 0% |
| spanish | 64 | 0.2126 | +0.027 | 0.096 | 0.441 | 0.968 | 2.058 | 0% |
| repo_code | 3327 | 0.0171 | +0.003 | 0.0000 | 0.025 | 0.367 | 1.944 | 8% |

Same aggregate as the general-profile run (0.0276): **qsa86, w8dense, skinny86, hostar_ce and pov are
exonerated** — the divergence is in stock vLLM's prefill. Alignment is correct (offset 0 gives
0.0143, ±1 gives 0.43), top-1 agrees 3294/3327, and the >0.1 deltas are scattered (runs of 1-4
positions), i.e. tiny differences that occasionally flip a MoE route or a near-tie and then move one
logprob by 0.1-2.

### 7.3 It needs >= 12 tokens, and it is not an async race

Same token prefix repeated 6x with a fresh salt, per-position spread over the repeats
(`aa_short.py`), stock+determinism server:

| prompt tokens | 4 | 8 | 10 | 12 | 14 | 16 | 17 | 20 | 24 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|
| max spread | 0 | 0 | 0 | 0.28 | 0.49 | 0.55-1.12 | 0.64-0.75 | 0.77 | 0.93 | 0.94-1.45 |
| exact positions | 3/3 | 7/7 | 9/9 | 0/11 | 0/13 | 0/15 | 0/16 | 0/19 | 0/23 | 0/27 |

(On the general profile 10 tokens was already unstable, 0.148 — so the exact boundary is
config-dependent; the *rule* is "short prompts are stable, longer ones are not".) 20 repeats at 28
tokens: every position varies, max spread 1.43. With `CUDA_LAUNCH_BLOCKING=1` (every launch
synchronous) the same 28/12-token prompts still vary and 8 is still exact → **not a missing
stream/event sync**.

### 7.4 What was ruled out by direct measurement at these exact shapes

20 identical calls each, all bitwise identical: `lm_head` [M,2048]x[124160,2048] for
M=8,9,10,16,64,1024; `log_softmax` over 248320; Marlin MoE M=8,9,10,16; QSA sparse attention
rows=8,10,16; a captured-graph `mm` replay at M=10; `persistent_topk` with k=512 > width
(width 2..7); `qsa_select_paged_prefill` at T=8/12/28; GDN chunked prefill at T=8/12/28/1024
(`gdn_short_probe.py`); a stale-cache probe that writes identical *valid* token slots (page 0 rows
0-15, page 1 rows 0-11 for 28 tokens) and fills everything else differently — QSA attention output
bitwise identical, so it reads no rows it did not write (`qsa_stale_probe.py`).

The TP collectives are also clean: 20 identical `all_reduce`s on 2 ranks with the engine's own
settings (`NCCL_P2P_DISABLE=1`, `NCCL_CUMEM_ENABLE=0`) are bitwise identical at 16 KB, 32, 40, 48,
64, 112 and 256 KB, 4 MB, and at the logits shape 12x124160 bf16 (3 MB) — `nccl_rep.py`.

### 7.5 What is left, and the next measurement

Every isolated op is deterministic at the shapes the engine uses, the launches are synchronous-
equivalent, the cache is read-before-write clean, and the floor survives with stock code only. The
remaining possibility is a *value-relevant per-request input* that the API-level probes cannot see —
most plausibly an attention-metadata/block-layout dependent path whose effect only appears when
there is more than one page's worth of work (12+ tokens), or a kernel whose grid/shape depends on the
*scheduler's* per-step token count in a way that differs between the two passes.

So: every isolated op, the collectives, the cache read path, the launch asynchrony and the
overlays are all excluded. What has not been reproduced outside the engine is the *exact* metadata a
real prefill step carries (block table, slot mapping, PLE prefetch with the real table, real
activation magnitudes). The decisive next step is a per-layer divergence dump, not more op tests: mount a `model.py`
variant (the `pov` overlay already owns that file, so add it there or in a copy) that, when
`VLLM_DUMP_LAYERS=<dir>` is set, hooks `Qwen4ExpDecoderLayer.forward` and saves the residual stream
of the *prefill* step for each layer to `<dir>/<req-hash>/L<n>.pt`, plus `num_scheduled_tokens` and
`block_table[:2]`. Two identical requests then give the first divergent layer and the metadata that
differed. The dump is ~50 lines and has to run once; without it the remaining search space is
"anything in 40 layers × 60 kernels that isolated tests do not reproduce".

## 8. Per-layer dump: the first divergence is *above* layer 0 (2026-12-04)

> **Superseded by §9.** This dump hooked Python code that never runs for these requests: prefills of ≤48
> tokens replay from CUDA graphs (`prefill_cudagraph_capture_token_sizes` up to 48), so the hooks only saw
> eager warm-up/dummy steps (ids `0,1,2,3,…` or all zeros, randomized per server start). The "stale ids" and
> "layer-0 rows differ" observations below compare those dummy steps, not the requests. The real cause is in §9.

The §7.5 dump was built (`patches/detdump/model.py`, mounted last; `patches/determinism/run_detdump.sh`,
`dump_diff.py`): it hooks `Qwen4ExpModel.forward` / `embed_input_ids` / `Qwen4ExpDecoderLayer.forward`
/ the GDN+QSA+MoE+PLE forwards and saves `hs` at layer entry and after each sub-module, for the first
`VLLM_DETDUMP_STEPS` steps whose token count is in `[LO,HI]`. Three sessions, ~10 steps each, the
three requests 27 tokens (prefill chunk `T=24`), dumped per rank under `results/detdump/r0/stepN/`.

Result (all three sessions identical in structure):

* Profile/warmup steps (`T=32`, synthetic ids) are **bit-identical** (`L00_in` 32/32 rows).
* The three identical requests are **not**: `L00_in` (the layer-0 input, i.e. the embedding + HC cat)
  differs on **6 of 24 rows** — 18 rows bit-equal, 6 rows *completely* different
  (max|Δ| 0.0602 / 0.0272, whole-row). Every later layer differs (input propagates).
* Same-token rows move by *exactly* the same amount (rows 0/6/18: 0.0602; rows 2/8/20: 0.0272) —
  a **per-token-id value change**, not a rounding/reassociation difference. A GEMM/attention
  reassociation would perturb all rows by ~1 ULP, never replace whole rows.
* No shift/permutation of the rows explains it (tested ±1..±4).
* `input_ids` captured at model-forward time is **stale** (e.g. `[86343,5,4,4,5,0,…]` for a prompt
  whose first ids are text tokens; one request's capture is all zeros), while the same step's outputs
  are coherent — the pinned input staging buffer is reused by adjacent steps.

So the nondeterminism enters in the **embedding stage, before any decoder kernel**: for Qwen4Exp that
stage is the token embedding plus the n-gram/PLE tables (`EngramConfig.cpu_offload=True`: tables in
pinned host RAM, `ple.start_prefetch(input_ids, query_start_loc, ngram_context)` per layer, host-side
gather), and it consumes step buffers via `input_ids`/`ngram_context` that are **not step-private**.

Switches measured on a live server, 4 identical requests, `prompt_logprobs` per position:

| switch | pos1 spread | pos9 spread | pos20 spread |
|---|---|---|---|
| stock, `ENGRAM=ram` (detdump session, 3 reqs) | 0.023 | 0.126 | – |
| `--no-async-scheduling` (4 reqs) | 0.038 | 0.406 | 0.069 |
| `--enforce-eager` (4 reqs) | 0.066 | 0.314 | 0.133 |
| `ENGRAM=disk` (`--engram-config.disk_offload true`, 4 reqs) | 0.013 | 0.116 | 0.096 |

(Rows come from different sessions/probes: compare a row against itself, not across rows; all are
non-zero, which is the point.)

None is a fix. `--engram-config.cpu_offload false` (tables in HBM) is not an option: the 10M-entry
PLE table is ~40 GB bf16.

### 8.1 Recommendation

No kernel switch and no env: the GPU side is bit-exact (§3, §7.4). The fix is a small overlay that
makes the embedding/PLE lookup own its inputs per step — either

1. clone `input_ids` **and** `ngram_context` into a step-private pinned tensor **when the step's
   inputs are prepared** (not lazily inside the model, by which time the shared buffer can already
   hold the next step's data), or
2. keep the shared buffer busy (an in-flight flag / event) until `embed_input_ids` and the last
   `ple.start_prefetch` of the step have read it.

Until one of these lands, repeated identical requests at batch 1 can differ (per-token discrete
embedding differences), and no `VLLM_*`/`CUBLAS_*` setting recovers bitwise identity.


## 9. Root cause and fix (2026-12-04 evening)

**Method.** `patches/detprobe` (stock `model.py` + an env-gated hook, `QWEN4_DETPROBE=<dir>`) logs, for every
*eager* step with 16-64 tokens (64 tokens ≤ T ≤ 4000 for the long run), the ids, positions and a bit-exact
per-row checksum of the embedding, the PLE n-gram inputs / prefetch-id buffer / freshly recomputed ids / looked-up
rows, every decoder layer in/out, every sublayer and every module under `mlp`, plus the Marlin MoE internals
(`sorted_token_ids`, `expert_ids`, both GEMMs). Server `--enforce-eager --no-async-scheduling
--no-enable-prefix-caching MTP=0` so the hooks see the real steps; client `patches/detprobe/client.py` (same
27-token prompt 4× with fresh `cache_salt`); diff `patches/detprobe/diff.py`. For the 3,328-token prompt the
prefill is eager anyway, so the full `general` overlay stack was probed (`patches/detprobe_pov` = pov's
`model.py` + the same hook).

**Finding 1, MoE row order (all prompt lengths ≥ ~10 tokens, decode too).** Embedding, PLE ids/lookups, GDN and
QSA layers were bit-identical across runs. The first difference was always a MoE block's routed-experts output on
1-3 token rows, with identical `hidden_states` and `router_logits` in. Inside: top-k ids and weights identical;
`moe_align_block_size` (stock CUDA op) wrote each expert's routes in a different order every run (it scatters
with atomics); and Marlin MoE's GEMM result for a row depends on where that row lands in the expert's blocks
(e.g. GEMM1 rows 138/147 differ). One flipped bit then moves near-ties and spreads through attention. With few
tokens an expert rarely gets more than one route, so short prompts looked stable.
Fix: `patches/detalign` replaces the op with a Triton kernel (one program per expert: `tl.histogram` over all
routes for the offsets, `tl.cumsum` for ranks) that writes the same layout with every segment in route order.
`test_detalign.py`: identical `num_tokens_post_padded`, `expert_ids` and tails, same route set per expert, route
order, bit-repeatable, over M = 1..8192 and block sizes 8-64 (`test_output.txt`). Cost per call: +1 µs at decode
sizes (10.4 vs 9.3 µs), +65-80 µs at 8K-token chunks.

**Finding 2, QSA top-k order (prompts past ~2K tokens).** With detalign, the 3,328-token prompt was exact up to
position 1665; the probe put the first difference in layer 3 (first QSA layer) `self_attn`, query rows ≥ 2051 only.
Each query row attends over at most 2,051 selected positions; beyond that the top-k selection is partial and
`persistent_topk` returns the set in a varying order (§3), which the sparse-attention accumulation follows. §7.1's
"selection starts at ~33K" was wrong for this path. The existing `patches/determinism` sort
(`VLLM_QSA_TOPK_SORT=1`) fixes it.

**Result** (`bench/det_check.py`, 3 runs each, fresh salt, one request at a time; `results/det_general_*`,
`results/det_bisect/`):

| general profile | prompt logprobs, 6 short texts | 3,328-token text | greedy decode, 5×256 tokens |
|---|---|---|---|
| stock overlays as shipped | 6/891 positions exact | 183/3328 | 0/5 sequences equal (diverge at token 0-59) |
| + detalign | 891/891 | 1819/3328 (from 1666) | 5/5, 1280/1280 logprobs exact |
| + detalign + determinism | 891/891 | 3328/3328 | 5/5, 1280/1280 |

Agent profile (DFlash2) with both overlays: also 4219/4219 prompt positions and 5/5 decodes bit-exact
(`results/agt_det/det_check.json`). Cost: ~2-5% single-stream decode, 6-10% at 4 streams, ~0.5% prefill
(`results/det_ab_table.md`), hence opt-in (`DET=1`).

Not covered: batch invariance (a request's bits still depend on what else is in the batch, and on prefix-cache
hits changing the prefill shape); the stock non-overlay path at long prompts (stock+detalign diverged from
position 1 at 3,328 tokens, so another order-dependent op lives in a kernel our overlays replace; not chased);
FP8-KV/1M and prompts beyond one 8K prefill chunk were not retested.
