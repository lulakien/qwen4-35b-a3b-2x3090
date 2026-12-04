# moefast: small-M MoE routing on sm_86 (and the int4 expert GEMV question)

Overlay: `patches/moefast` (opt-in, `OVERLAYS=... moefast`, env `QWEN4_MOEFAST=1`). Test:
`patches/moefast/test_moefast.py` (output `test_output.txt`). Phase 2 probe: `patches/moefast/phase2_probe.py`.

## 1. What runs per MoE layer (stock, Qwen4 at TP=2 on sm_86)

Traced from code (`Qwen4ExpSparseMoeBlock` -> `Qwen3NextSparseMoeBlock` -> `FusedMoE` runner):

| step | code | kernel(s) |
|---|---|---|
| router GEMM, bf16 [M, 2048] x [256, 2048]^T -> **bf16** logits | `GateLinear.forward` tier 7 (`out_dtype` is never set; tiers 1-6 are Hopper/Blackwell/ROCm) -> `ReplicatedLinear` -> with skinny86: `Qwen4ExpLowLatencyLinearMethod` -> `skinny86.linear` (plan BN16/BK64/split-K 8 for M = 2..16; M = 1 -> `F.linear`); without skinny86: `F.linear` (cuBLAS) | 1 (skinny86, fused split-K) or cuBLAS |
| softmax top-8, renormalize | `FusedTopKRouter` -> `fused_topk` -> `ops.topk_softmax(..., is_padding)`; config: softmax scoring, 256 experts, top-8, `norm_topk_prob` = True (Qwen4ExpTextConfig default), no bias, no grouping, no EPLB | `topkGating<8, 256, 4, 16, 32, int, bf16, softmax>` |
| Marlin alignment | `fused_marlin_moe` -> `moe_align_block_size(topk_ids, block_size_m, 256, ignore_invalid_experts=True)`; `block_size_m` = 8 for every M < 230 | `moe_align_block_size_kernel` + `count_and_sort_expert_tokens_kernel` |
| experts | `moe_wna16_marlin_gemm` x2 + activation + `torch.sum` over top-k | 4 |

The shared expert (and its sigmoid `shared_expert_gate`, a separate 2048 -> 1 linear) is not part of routing. Graph
padding rows come in through `forward_context.is_padding` (`VLLM_MOE_SKIP_PADDING=1` default): `topk_softmax`
writes expert id -1 for them and the align op skips ids outside [0, E).

Stock `topkGating` arithmetic, read from the sm_86 SASS in `_moe_C_stable_libtorch.abi3.so` (and confirmed bitwise
by the test): fp32 logits from bf16; per thread 8 consecutive experts (one 16-byte load); max reduce; `expf`
(full-precision, FFMA.SAT/RM + MUFU.EX2, not `__expf`); per-thread sequential sum from 0, then xor-butterfly
16, 8, 4, 2, 1; `1.f / sum` (IEEE, MUFU.RCP + Newton + slow path), `p = e * recip`; repeated argmax with lower
index winning ties, removed entries set to -10000; `selected_sum` in selection order; finally
`scale = (float)routed_scaling_factor / (sum > 0 ? sum : 1)` (IEEE division) and `w *= scale`.

## 2. Design (patches/moefast)

Hook point: `MoERunner._forward_impl` (patched `runner/moe_runner.py`), where the runner calls its gate. With
`QWEN4_MOEFAST=1` and 1 <= M <= MAX_M (default 8), `moefast.runner_route(runner, hidden_states)` replaces both the gate GEMM and
`router.select_experts`; it returns `(topk_weights, topk_ids)`, which the modular branch of `_apply_quant_method`
uses in place of `select_experts`. The Marlin alignment produced in the same kernel is stashed (keyed by the
`topk_ids` data_ptr / shape / dtype / E / block_size) and taken once by the patched `experts/marlin_moe.py`
in place of `moe_align_block_size`. The hook runs inside the `moe_forward` custom op, so it is plain eager code
under torch.compile and is captured into the CUDA graphs like the stock kernels.

Kernels per MoE layer (shipped config; stock is gate GEMM + topkGating + moe_align + count_and_sort = 4):

| case | moefast |
|---|---|
| M = 3..4, skinny86 overlay on (production) | **1**: `_moefast_kernel` FUSE=True (gate GEMM + routing + alignment) |
| M = 1, 2, 5..8, or any M <= 8 without skinny86 | 2: stock gate GEMM + `_moefast_kernel` FUSE=False (routing + alignment) |
| M > 8 (`QWEN4_MOEFAST_MAX_M`, <= 16) | 3: stock gate GEMM + topkGating + detalign's Triton align kernel (copied into moefast.py) |

The fused kernel is correct (bitwise) at every M = 2..16 and is tested there, but section 4's sweep showed it only
beats "stock gate + routing kernel" at M = 3..4. The fused CTA that runs the tail is one of the GEMM CTAs, so it has
the GEMM's warp count: with 4 warps the tail is slow above 4 rows, with 8 the GEMM tiles slow down. Above M = 8
the one-CTA tail (6.4 µs at M = 16) loses to stock topkGating + detalign, hence MAX_M = 8.

Fused kernel (`_moefast_kernel`, FUSE=True): the grid is skinny86's own plan for (E=256, K=2048, M) (BN 16, BK 64,
split-K 8 -> 16 x 8 = 128 CTAs). Each CTA runs exactly skinny86's tile arithmetic (same `tl.dot` shapes, fp32
partials), the last CTA of each N-tile (arrival counter, `atomic_add(sem="acq_rel", scope="gpu")`) sums the 8
partials in split order and rounds to bf16 -> the router logits are bitwise skinny86's. The last tile to finish
(second counter) runs the routing tail with `.cg` loads and resets the counters, so the persistent workspace
(per device and stream) is ready for the next layer / graph replay.

Routing tail (one CTA, one warp per token row (2 / 4 / 8 / 16 warps for row buckets 2 / 4 / 8 / 16), 256
experts in registers):
* softmax with topkGating's arithmetic: fp32 from bf16, row max, `libdevice.exp` (= CUDA `expf`), per "thread"
  8 consecutive experts summed sequentially, then the 32-lane xor butterfly (16, 8, 4, 2, 1) as reshapes,
  `recip = div_rn(1, sum)`, `p = e * recip`;
* top-8 by 8 rounds of a row max over int32 keys `(order-preserving bf16 bits << 8) | (255 - expert)`: the
  bf16 logit order with ties to the lower expert id. That equals stock's order on p (fp32 argmax, ties to lower
  id) unless two different logits collapse to the same p, which needs logits within ~2^-14 of the row max
  difference scale near zero, or p underflow; rows where a selected / next-in-line logit is within 2^-11 of
  zero or has p == 0 rerun stock's exact fp32 loop on p (-10000 for removed entries);
* `w = p * div_rn(1, selected_sum)` (stock multiplies by an IEEE reciprocal; dividing per weight differs by
  ulps), padding rows (`forward_context.is_padding`) -> id -1;
* Marlin alignment without atomics: per expert a bitmask of the token rows that picked it (one row reduction),
  count = popc, padded to block_size, exclusive cumsum -> segment offsets; each route's slot is
  `offset[expert] + popc(mask[expert] & ((1 << row) - 1))`. Since a token picks an expert at most once, this is
  exactly the flattened route order inside each segment. Fill sorted_ids with numel and expert_ids with -1
  first, then scatter. That is the detalign layout, and no slot depends on timing.

Outputs (`topk_weights`, `topk_ids`, `sorted_ids`, `expert_ids`, `num_tokens_post_padded`) are allocated per call
like the stock ops; only the split-K partials, bf16 logits, counters and the 2E-int scratch are persistent.
Nothing synchronises with the host, so CUDA graphs capture it.

Eligibility (checked once per layer, logged at INFO; anything else -> stock path): FusedTopKRouter with softmax,
no EPLB, no capture_fn, bf16 contiguous gate weight with 256 rows, no bias / out_dtype / specialised GateLinear
tier, top_k a power of two <= 16, routed_scaling_factor 1, no routed_input_transform, no DBO / naive dispatch /
PCP / sequence parallel, no expert_map, non-monolithic quant method, int32 topk ids, no DP metadata, bf16
hidden states. The fused path additionally needs `vllm.models.qwen4_exp.nvidia.low_latency_gemm._SKINNY86` and
the gate's quant method to be `Qwen4ExpLowLatencyLinearMethod`, meaning the stock gate would run skinny86's tiles.
That is the condition for bitwise logits.

## 3. Exactness and determinism (patches/moefast/test_output.txt, ALL_OK)

Real router weights (layers 0, 13, 27, 39 and the MTP layer; 41 gates loaded, nothing else), M in
{1, 2, 3, 4, 6, 8, 9, 12, 16}, 6 input kinds (randn, clustered, duplicated rows, scaled, near-zero, all-zero
logits), with and without CUDA-graph padding rows, both gates (skinny86 and cuBLAS); fused where skinny86 has a
plan (forced at every M = 2..16 so the fused kernel is covered beyond the shipped M = 3..4), else gate + kernel:
* (a) `topk_ids` equal and `topk_weights` **bitwise** equal to `torch.ops._moe_C.topk_softmax` on the stock
  gate's logits: 280 / 280 calls at every M (17,080 token rows, incl. 1,520 padding rows -> id -1). Fused logits are
  bitwise skinny86's (M = 2..16). Extra test `test_moefast_subnormal.py`: logit gaps of 80..120, where stock
  produces subnormal weights: still bitwise.
* (b) alignment == a torch reference of the contract (experts ascending, segments padded to block_size, route
  order inside a segment, tail sorted_ids = numel, tail expert_ids = -1, ntp = total), == the original detalign
  kernel, == the stock CUDA op up to the order inside segments, 280 / 280 at every M. M = 17 .. 8192 via
  `align()` (detalign's kernel): contract and stock sets, with and without padding ids.
* (c) 20x repeat and CUDA-graph replay (4 layers per graph, 30 inputs x 3 replays, random padding): bit-identical
  at M = 1 / 3 / 8 / 16; concurrent streams OK (per-stream scratch and counters).
* (e) end to end through the patched files: `runner_route` on a runner-shaped object (eligibility, skinny86
  detection, stash) -> patched `fused_marlin_moe` with random int4 Marlin experts at the TP=2 shapes: output
  bitwise equal to stock topk + detalign layout, repeatable and graph-replayable, at M = 1, 3, 4, 8 (moefast),
  12, 16, 24, 64 (stock router + detalign kernel), for both gates. The patched `moe_runner.py` and `marlin_moe.py`
  import with the hook active.

## 4. Timing (CUDA graph of 40 distinct layers back to back, min of 5 x 50 replays, µs per layer)

Routing part = router GEMM + top-k + Marlin alignment, GPU 1 (RTX 3090):

| M | stock (skinny86 gate + topkGating + CUDA align) | stock router + detalign | **moefast as shipped** | what runs | saving vs stock | vs detalign |
|---|---|---|---|---|---|---|
| 1 | 10.44 | 7.91 | **6.31** | gate + 1 kernel | -4.13 | -1.60 |
| 3 | 10.77 | 8.26 | **6.62** | 1 fused kernel | -4.15 | -1.64 |
| 4 | 10.77 | 8.31 | **6.65** | 1 fused kernel | -4.12 | -1.66 |
| 8 | 10.77 | 8.54 | **7.68** | gate + 1 kernel | -3.09 | -0.86 |
| 16 | 10.94 | 8.75 | **8.75** | stock router + detalign | -2.19 | 0 |

Per 40 MoE layers + MTP that is ~0.17 ms per decode step at M = 3 vs stock (~0.07 ms vs detalign). Other rows
(same run): without skinny86 (cuBLAS gate) stock is 11.89 / detalign 9.44 / moefast 7.95 µs at M = 3. Forced
fused kernel: 6.62 (M = 3), 8.45 (M = 8), 13.72 (M = 16). Gate + routing kernel: 6.83 (M = 3), 7.68 (M = 8),
10.1 (M = 16). Components: skinny86 gate GEMM 3.3-3.8; stock topkGating + align 7.1-7.2 (two align kernels, the
biggest cost); topkGating + detalign 4.6-5.0; moefast routing kernel alone 3.0 (M = 1), 3.3 (M = 3-4), 4.1 (M = 8),
6.4 (M = 16).

Sweep (`tune_moefast.py`): the tail is fastest with one warp per row. An ablation of the tail at M = 16 found the
alignment part costs 0.5-0.8 µs and the exact-fallback branch costs nothing. The rest is the one-CTA softmax /
top-k over 16 x 256 values. Spreading rows over several CTAs (each does softmax/top-k for 1-4 rows, and the
last-arriving CTA does the alignment) would make M = 9..16 cost about the M = 4 tail plus the alignment, an
estimated ~0.5-1 µs below detalign. That is not done.

Marlin MoE for comparison (alignment + gate_up + act + down + sum, random int4 experts): 27.7 / 45.5 / 84.3 /
125.7 µs at M = 1 / 3 / 8 / 16. The routing saving is ~9 % of the MoE layer at M = 3.

## 5. Integration

* Enable: `OVERLAYS=...,skinny86,...,moefast` (the env file sets `QWEN4_MOEFAST=1`). It mounts `moefast.py` at
  `/moefast/moefast.py` plus patched `fused_moe/runner/moe_runner.py` and `fused_moe/experts/marlin_moe.py`
  (stock hashes in `stock.sha256`, diff in `stock.diff`, 2 small hunks each). No other overlay mounts these files.
* `QWEN4_MOEFAST=0` (or the overlay mounted without its env file): the module is never imported, both hooks are
  `None` checks, so behaviour is exactly stock (or detalign's, if that overlay is also mounted).
* Switches: `QWEN4_MOEFAST_FUSE=0` uses the stock gate GEMM + the routing kernel (2 kernels) at M = 3..4 too
  (+0.2 µs); `QWEN4_MOEFAST_MAX_M=n` (default 8, at most 16) sets the largest M moefast routes;
  `QWEN4_MOEFAST_DETALIGN=0` sends the Marlin calls that moefast did not route (M > MAX_M) to the stock CUDA align
  op instead of detalign's kernel (then M > MAX_M is stock, and not deterministic).
* detalign: moefast does not mount `moe_align_block_size.py`, so the two coexist. With both mounted, the Marlin
  path never reaches the stock align op anyway (moefast stash for M <= MAX_M, its copy of detalign's kernel above),
  and detalign's module covers any other caller. moefast alone already gives deterministic Marlin routing at
  every M, so `DET=1` could use `moefast` in place of `detalign` (keep `determinism`).
* skinny86: the fused path engages only when skinny86 is loaded and owns the gate (production overlays). Without
  it moefast still routes M <= MAX_M (cuBLAS gate + 1 kernel), bitwise equal to stock topk on cuBLAS logits.
* M = 1: skinny86 sends M = 1 to `F.linear`, so moefast keeps that GEMM and runs the routing kernel after it.
* Not exercised in a live server here (the rules said not to start one): the hook paths and eligibility checks
  were tested through a runner-shaped stand-in and the real patched modules. First live check: start with the
  overlay, look for the per-layer "moefast on ..." log line, and compare greedy outputs with `DET=1`.
* Startup: one INFO record per MoE layer from the `moefast` Python logger ("moefast on <layer>: ..."). Triton
  compiles one variant per row bucket (TBM = next power of two of M) during CUDA-graph capture.

## 6. Phase 2: small-M int4-g32 GEMV on Marlin's layout (verdict: not implemented)

Probe: `patches/moefast/phase2_probe.py` (output at the end of `test_output.txt`).

* Layout is decodable in place: the output of `gptq_marlin_moe_repack` (what vLLM keeps; no second copy needed) is
  a static bit permutation inside 16 x 64 tiles. Word `w` of k-tile row `kt` (`s = w // 128`, lane `i = (w % 128)
  // 4`, `j = w % 4`, `t = i % 4`, `col = i // 4`), nibble `ν` -> interleave `[0,2,4,6,1,3,5,7][ν]` -> (block,
  row) = 0:(0,2t) 1:(0,2t+8) 2:(1,2t) 3:(1,2t+8) 4:(0,2t+1) 5:(0,2t+9) 6:(1,2t+1) 7:(1,2t+9); `k = 16 kt + row`,
  `n = 16 (4s + j) + col + 8 block`. Scales: original column n is stored at `(n//64)*64 + (n%8)*8 + (n%64)//8`.
  Both verified bitwise against the repack / permute ops. One 16-byte load (4 words) per thread covers 2 x 4 output
  columns x 8 k rows.
* Prototype Triton gate_up GEMV over that layout (fp32 dequant and accumulate, split-K partials; no act, partials
  not reduced): correct (max error 6e-7 vs fp64; Marlin, which rounds to bf16, is at 0.018), but slow:

| M (distinct experts) | Marlin gate_up µs (GB/s) | Marlin down µs (GB/s) | Triton prototype gate_up µs (GB/s), best split |
|---|---|---|---|
| 3 (22) | 21.5 (602) | 13.5 (480) | 75.6 (172) |
| 8 (57) | 46.7 (720) | 29.6 (567) | 206 (163) |
| 16 (106) | 78.5 (797) | 44.0 (711) | 456 (137) |

* Marlin's gate_up GEMM already runs at 600-800 GB/s at these M (65-85 % of the 3090's 936 GB/s), so 650+ GB/s
  for gate_up is no win over Marlin. The ~395-455 GB/s figure is for the whole MoE layer (27.7 / 45.5 µs at
  M = 1 / 3). At M = 3 the layer is about 21.5 gate_up + 13.5 down + about 10 µs of small kernels (alignment, SiLU-mul,
  weighted top-k sum, launch floors).
* Matching Marlin from Triton needs Marlin's inner-loop tricks: wide loads, LOP3 / PRMT magic-number int4 -> bf16
  conversion, tensor-core MMA on the dequantised tiles even at M = 3, and its striped work split. That is far
  more than a few hours. The 3.5-4.5x gap of a straightforward kernel suggests the per-nibble shift / convert /
  FMA dequant path is instruction-bound well below bandwidth.
* If this is pursued, the target is **not** gate_up. It is the tail of the layer: a down-projection kernel that
  folds in SiLU-mul and the top-k weighted sum (deterministic, fixed order), replacing the down GEMM (480 GB/s at
  M = 3), the activation kernel and `torch.sum`. Upside at M = 3: down at ~700 GB/s is ~9.3 µs instead of 13.5,
  plus ~2-4 µs of kernels removed, so ~6-8 µs per layer (~15 %), ~0.3 ms per decode step over 41 layers. That
  only pays if the dequant inner loop gets close to Marlin's. Recommended order: first try Marlin's own small-M
  knobs on down (`moe_block_size`, thread config; not `use_atomic_add`, which breaks determinism), then a CUDA
  (not Triton) kernel built on Marlin's dequant helpers.
