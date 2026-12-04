# qsamr: multi-row QSA prefill kernel for sm_86 (opt-in overlay)

Scope: the prefill call of `_qsa_sparse_paged_gqa_splitk_kernel` (see `notes/qsa-sm86.md` for the geometry and
the qsa86 tuning this builds on). Served geometry per TP2 rank: 8 query heads, 1 KV head, head_dim 256, page 16,
compress ratio 4, 512 selected compressed blocks per row (2051 selection columns), bf16 paged KV.

Overlay: `patches/qsamr/` = the qsa86 `ops/qsa.py` plus additive code (`stock.diff` is the whole change vs
`patches/qsa86/qsa.py`). Enable with `OVERLAYS="... qsa86 qsamr"` (qsamr **after** qsa86: both mount the same
path, the later one wins; qsamr's `env` also sets `QWEN4_QSA86=1`, so qsamr alone is the same thing).

## 1. Design

qsa86 prefill runs one CTA per query row (grid `[rows,1,1]`, `BLOCK_N=16`, 4 warps). Each CTA streams its row's
~2048 selected tokens (1 KB of K+V each) and does `[8 heads x 256] x [256 x 16]` MMAs, i.e. M=8 padded to the
m16 MMA shape: half of every tensor-core instruction is padding, and every K/V tile is fetched once per row
(~15 GB per 7616-row call, served mostly by L2).

qsamr gives one CTA `R` adjacent query rows (M = 8R MMA rows) and streams the **union** of their selections
once, masking each row to exactly its own selection:

1. **Prep kernel** `_qsamr_union_kernel` (one program per R-row block):
   * keys `(slot, block_id, row)` packed in an int32 (slot = first row of the block with the same request, so a
     block that straddles requests keeps them apart); invalid ids (`-1`, ids past `min(visible,512)` columns,
     ids `>= PAGE_TABLE_WIDTH*16/4`, rows with an invalid request) are dropped exactly where split-K masks them;
   * sorted: rows that are already monotone (ascending, or descending as with `VLLM_QSA_TOPK_SORT=1`) take
     `log2(R)` bitonic merges; any other order takes a full `tl.sort` — both give the same sorted keys;
   * dedup + per-entry row bitmask (segmented OR via cumsum/cummax), compaction to `meta[e] = row bits | slot<<16
     | ntok<<21` and the entry's physical cache row (block table resolved once per entry, not per row);
   * one extra entry per distinct (slot, open group) for the rows' open-group **tails** (the `seq_len % 4`
     causal tokens split-K appends after the selected blocks); the attention kernel masks each row to its own
     tail range; the entry carries the longest tail so no unwritten token is ever loaded;
   * **fallback**: if `union_tokens x R > fallback_pct% x sum(rows' selection sizes)` the block is marked
     (`count = -1`) and its rows go through split-K instead (see 4).
2. **Attention kernel** `_qsamr_attention_kernel` (grid `[rows/R, kv_heads]`): FlashAttention-style loop over
   the block's union in `BLOCK_N`-token tiles: `S = Q[8R x 256] K^T`, `S *= scale*log2e`, masked to `-1e20`
   where the row does not attend the column, exp2 online softmax, `P.to(bf16) @ V`; epilogue identical to
   split-K's 1-split path (`acc / max(l, 1e-20)` (x output_scale), zero rows with `l == 0`, **bf16 rounding of
   the attention output, then fp32 `sigmoid(gate)` multiply**, bf16 store). The PV product is split into
   `num_dv` head-dim chunks (4 x 64) so every `tl.dot` has `N <= M`; with N=256 > M Triton's chained-dot rule
   puts all warps along N (`warpsPerCTA=[1, w]`), which forces cross-warp row reductions and was 25-40%
   slower.
3. **Fallback kernel** `_qsamr_fallback_kernel` (grid `[rows, kv_heads]`): early-exits unless the row's block is
   marked, then inlines `_qsa_sparse_paged_gqa_splitk_kernel` at the qsa86 prefill config (16, 1 split, 4
   warps). With `fallback_pct=1` every block falls back and the output is `torch.equal` to qsa86.

Everything is integer/deterministic: no atomics, fixed reduction trees; the union order is the sorted block-id
order, so the output is a pure function of each row's selected **set** (bitwise invariant to the order top-k
emits ids — split-K is not).

## 2. What it computes (quality neutrality)

Row r attends exactly: the tokens of its first `min(visible_r, 512)` listed blocks that are valid, plus its
open-group tail `[4*visible_r, seq_len_r)`, with split-K's validity rules (request range, `page <
PAGE_TABLE_WIDTH`, `0 <= physical page < num_cache_blocks`). Scale, `-1e20` mask value, `-1e20` running-max
init, exp2 domain, bf16 P, `l > 0` guard, `max(l, 1e-20)`, bf16 output rounding before the fp32 sigmoid gate:
all mirrored. There are no sinks / softcap / sliding window in this kernel. Only differences: fp32 accumulation
order (tile boundaries and token order) and the resulting bf16 rounding of P.

One pathological input differs from split-K by construction: a row listing the **same block id twice** (split-K
attends it twice, qsamr once). The indexer's top-k returns distinct ids, so this does not happen in serving.

## 3. Results (RTX 3090, GPU 1, pinned image; `bench_qsamr.py`, JSON in `patches/qsamr/out/`)

**Selections are synthetic.** A real capture (`capture/`: dump-hook overlay + `run_capture.sh`, one eager
64K-token prefill) was prepared but never ran: during the whole session another agent's server / benchmark
matrix occupied both GPUs (`launch/serve.sh` refused: GPU busy / another server). Run it when the box is free
(section 6) and re-check the numbers with `bench_qsamr.py --dump`.

Synthetic indexer: per-row indexer query = AR(1) walk (correlation `rho` between adjacent rows), scores =
q.k_block over the row's visible blocks + a recency bonus, top-512 (distinct, ascending). Overlap statistics
it produces (7616-row chunk ending at the context):

| selection | ctx | adjacent-row Jaccard | union of 8 rows / 512 |
|---|---|---|---|
| rho 0.995 | 16K / 64K | 0.89 / 0.84 | 1.25 / 1.38 |
| rho 0.97 (default) | 16K / 64K | 0.75 / 0.65 | 1.63 / 2.03 |
| rho 0.9 | 16K / 64K | 0.59 / 0.45 | 2.21 / 3.05 |
| iid random (worst case) | 16K / 64K | 0.09 / 0.02 | 4.58 / 7.03 |

Timing: CUDA-graph replay, interleaved, median; qsa86 = the split-K prefill launch at (16, 1, 4); qsamr
includes the prep kernel (shown separately) and the fallback launch. Default config R=8 (M=64), BLOCK_N=64,
4 warps, 1 stage, 4 PV chunks, fallback 300%.

rho 0.97, by rows and context (`out/bench_rho097.json`; "dense" = chunk at positions 0..rows-1, so rows below
position 2048 select their full causal prefix):

| rows | dense: qsa86 → qsamr | 16K | 64K |
|---|---|---|---|
| 600 | 0.156 → 0.105 ms (1.48x) | 0.758 → 0.407 (1.86x) | 0.731 → 0.486 (1.50x) |
| 1088 | 0.386 → 0.221 (1.75x) | 1.380 → 0.798 (1.73x) | 1.530 → 1.015 (1.51x) |
| 2048 | 1.232 → 0.554 (2.22x) | 2.645 → 1.616 (1.64x) | 2.735 → 1.978 (1.38x) |
| 4096 | 3.787 → 1.569 (2.41x) | 5.061 → 2.865 (1.77x) | 5.285 → 3.582 (1.48x) |
| 7616 | 8.101 → 3.515 (2.30x) | 9.472 → 4.947 (1.91x) | 10.073 → 6.329 (1.59x) |

Prep kernel: 0.03 ms (600 rows) … 0.23-0.25 ms (7616 rows). Cold L2 (`--flush 1`, 32 MB write between
replays): same ratios (7616@16K 1.91x, @64K 1.58x; `out/bench_rho097_coldL2.json`).

7616 rows, overlap sensitivity (`out/bench_rho090.json`, `bench_rho0995.json`, `bench_random.json`):

| selection | 16K: qsa86 → qsamr | 64K |
|---|---|---|
| rho 0.995 | 9.55 → 3.88 ms (2.46x) | 9.84 → 4.27 (2.30x) |
| rho 0.97 | 9.47 → 4.95 (1.91x) | 10.07 → 6.33 (1.59x) |
| rho 0.9 | 9.64 → 6.76 (1.43x) | 11.40 → 11.06 (1.03x, 58% of blocks fell back) |
| iid random | 10.57 → 10.83 (0.98x, all blocks fell back) | 15.71 → 16.09 (0.98x, all fell back) |

So the 2x target is met when adjacent rows' selections overlap like rho >= ~0.98 (Jaccard >~0.8) and at
dense/short contexts (2.2-2.4x from 2048 rows); at moderate overlap it is 1.4-1.9x; with no overlap the
fallback caps the loss at the prep + early-exit overhead (~2-3%). Without the fallback, iid-random selections
were 0.53-0.76x.

The speedup is set by the union width: the attention kernel runs at ~45 TFLOPS (R=8) / ~70 TFLOPS (R=16) of
executed MMA work (cuBLAS bf16 peak measured 88 TFLOPS on this card), i.e. it is tensor-core bound and the
cost is ~ union columns x M. qsa86 split-K executes 2x its useful MMA work (M=8 padded to 16).

**R=16 option** (`QWEN4_QSAMR_CONFIG=513,16,32,8,1,4,450`; M=128, 8 warps): 10-20% faster than R=8 at high
overlap (rho 0.995: 2.97x / 2.65x; dense 7616: 2.64x) but worse at low overlap and below ~4096 rows (fewer,
longer CTAs; 600 rows @16K 0.79x). Its fallback threshold must be higher than R=8's (~450%: the M=128 kernel is
cheaper per pair; at 300% it falls back too eagerly, e.g. 64K rho 0.97 1.34x vs 1.59x). Pick it only if the
real-selection capture shows union8/512 <~ 1.4.

Configs tried and dropped: one CTA per 2/4 rows (M=16/32: little waste, but 25-35 TFLOPS); BLOCK_N 32 + 2
stages (cp.async pipelined, still slower than 64 x 1 stage); a single PV dot with N=256 (warps along N); an
adaptive per-block 16-row/2x8-row choice (two launches: the second launch's stragglers serialize, net loss);
entry prefetch (no gain at BLOCK_N=64).

### Accuracy vs fp64 (`test_qsamr.py`, all rows of each case)

Reference: fp64 softmax(q.k * 1/16) @ v over each row's split-K token list, times fp64 sigmoid(gate).
Both kernels output bf16, so their error floor is one bf16 rounding of the output (~2^-9 relative).

| case | rows | max abs err qsa86 / qsamr | RMS err qsa86 / qsamr | ref RMS |
|---|---|---|---|---|
| dense (full prefix below 2048) | 600 | 1.074e-2 / 1.074e-2 | 2.176e-4 / 2.189e-4 | 8.50e-2 |
| dense | 1088 | 9.945e-3 / 9.945e-3 | 1.716e-4 / 1.726e-4 | 6.66e-2 |
| dense | 4096 | 9.798e-3 / 9.798e-3 | 9.980e-5 / 1.004e-4 | 3.81e-2 |
| dense | 7616 | 1.156e-2 / 1.156e-2 | 8.161e-5 / 8.196e-5 | 3.06e-2 |
| 16K | 600 | 6.899e-4 / 6.899e-4 | 5.521e-5 / 5.525e-5 | 1.98e-2 |
| 16K | 1088 | 8.055e-4 / 8.055e-4 | 5.514e-5 / 5.518e-5 | 1.97e-2 |
| 16K | 4096 | 7.655e-4 / 7.655e-4 | 5.521e-5 / 5.525e-5 | 1.98e-2 |
| 16K | 7616 | 8.284e-4 / 8.284e-4 | 5.522e-5 / 5.524e-5 | 1.98e-2 |
| 64K | 600 | 9.193e-4 / 9.193e-4 | 5.517e-5 / 5.523e-5 | 1.97e-2 |
| 64K | 1088 | 8.477e-4 / 8.477e-4 | 5.505e-5 / 5.508e-5 | 1.97e-2 |
| 64K | 4096 | 9.129e-4 / 9.129e-4 | 5.509e-5 / 5.511e-5 | 1.97e-2 |
| 64K | 7616 | 9.088e-4 / 9.088e-4 | 5.513e-5 / 5.515e-5 | 1.97e-2 |
| 64K iid random (all blocks fall back) | 4096 | 8.781e-4 / 8.781e-4 | 5.512e-5 / 5.512e-5 | 1.97e-2 |
| 64K, q x4 (peaky softmax) | 4096 | 1.446e-2 / 1.446e-2 | 6.303e-4 / 6.304e-4 | 2.63e-1 |
| 3 requests, ~20K (blocks straddle requests) | 3000 | 8.899e-4 / 8.899e-4 | 5.505e-5 / 5.508e-5 | 1.97e-2 |
| 5 requests, dense | 1500 | 9.757e-4 / 9.757e-4 | 6.918e-5 / 6.929e-5 | 2.49e-2 |

Max errors are identical (both are one bf16 output rounding); RMS within 0.6%. Test asserts qsamr max <=
1.5x qsa86 (+1 ulp) and RMS <= 1.25x.

### Determinism

5 repeated calls bitwise equal; output bitwise identical for ascending, descending and shuffled top-k id
order (qsa86 differs between them); `fallback_pct=1` (all blocks through split-K) is `torch.equal` to qsa86.
Cross-process: the sha256 of the fixed case printed by two separate `docker run`s is identical (`eaf6fc97dfd85294…` for 4096 rows @64K in both runs).
No float atomics (integer-only prep, no atomics at all).

## 4. Dispatch rule

`qsa_sparse_paged_attention` → `_use_qsamr(...)` is True only if **all** of:
`QWEN4_QSAMR=1`, capability `(8, 6)`, `use_prefill_config`, bf16 cache (not fp8), logical indices
(`valid_counts is None`, i.e. not HiSparse), `rows >= min_rows`, power-of-two group size and compress ratio,
`page % compress_ratio == 0`, `PAGE_TABLE_WIDTH*page/compress_ratio <= 65536` (block ids fit 16 bits). Every
other call returns to the qsa86 code path unchanged (`_select_config` is untouched; the test checks all
65,536 decisions against `patches/qsa86/qsa.py`).

`min_rows` = 513: the same boundary as qsa86's own prefill config (`bp > 512`), so qsamr only ever replaces
the (16, 1, 4) split-K launch it was measured against; at 256 rows qsamr loses (0.66-0.91x, too few CTAs).

Tuning knob (env only): `QWEN4_QSAMR_CONFIG="min_rows,block_rows,block_n,num_warps,num_stages,num_dv,
fallback_pct"` (a prefix is enough; defaults `513,8,64,4,1,4,300`).

## 5. Integrator notes

* Mount order: `OVERLAYS="... qsa86 qsamr"` (or qsamr alone; its `env` sets `QWEN4_QSA86=1` and
  `QWEN4_QSAMR=1`). Without `QWEN4_QSAMR=1` the file behaves exactly as qsa86.
* Warmup: `warmup_qsa_sparse_paged_attention` also compiles the three qsamr kernels when the env is set
  (test: a real call afterwards compiles nothing). First compile ~4 s.
* Resources (R=8 default): attention kernel 4 warps, 255 regs, ~50 B/thread of spills, 96 KB smem (Q 32 KB +
  K 32 KB + V 32 KB) → 1 CTA/SM; prep kernel 8 warps; fallback kernel = split-K (16, 1, 4).
* Scratch per call: `int32 [2, ceil(rows/8), 8*512+8]` + counts = ~31 MB at 7616 rows (from the torch
  caching allocator; transient). If the server runs at a tight `--gpu-memory-utilization`, check the
  profiling run covers it (it does if the profile run takes this path, i.e. a >512-row prefill).
* `VLLM_QSA_TOPK_SORT=1` (DET mode): compatible. qsamr's output is a function of the selected *set* (union is
  processed in sorted block order), so the sort is redundant for qsamr but harmless; descending rows take the
  merge-only fast path. qsamr is deterministic and batch-invariant per block as long as the row→block
  partition is the same — note that the 8-row grouping depends on the row's offset in the prefill slice
  (`num_decode_tokens` and earlier requests shift it), so bitwise equality across *different batch
  compositions* is not guaranteed (DET mode's contract is batch 1, where it holds).
* Not covered: fp8 KV (byte-decode path), HiSparse physical indices, decode/verify, rows <= 512 — all stay on
  qsa86.
* The fallback launch is always issued (grid rows x kv_heads, early exit); with real data it should be near
  idle.

## 6. Files and how to rerun

`patches/qsamr/`: `qsa.py` (overlay), `mounts.txt`, `env`, `stock.diff` (vs `patches/qsa86/qsa.py`),
`test_qsamr.py`, `bench_qsamr.py`, `common_qsamr.py` (inputs, launchers, fp64 reference),
`dev/run.sh` (locked `docker run` on GPU 1 with the overlay mounted), `dev/final_runs.sh` (the runs above),
`out/` (JSON + logs), `capture/` (real-input capture: `make_capture.py` builds a dump-hook copy of qsa.py,
`run_capture.sh` starts an eager MTP=0 server through `launch/serve.sh` under the GPU lock, sends one ~64K-token
prompt via `client.py`, dumps two QSA layers' prefill inputs of rank 0 to `capture/dumps/`, stops the server).

    patches/qsamr/dev/run.sh /k/test_qsamr.py
    patches/qsamr/dev/run.sh /k/bench_qsamr.py --rows 1088,4096,7616 --ctx dense,16384,65536
    patches/qsamr/capture/run_capture.sh            # needs both GPUs free and ~45 GB host RAM
    patches/qsamr/dev/run.sh /k/bench_qsamr.py --dump '/k/capture/dumps/*.pt' --rows all --stats 1 \
        --configs 8/64/4/1/4,16/32/8/1/4/450
    patches/qsamr/dev/run.sh /k/test_qsamr.py --dump '/k/capture/dumps/*.pt'


## End-to-end result (2026-12-04, real selections)
On the round-4 general profile, adding qsamr made cold prefill slightly slower: 16K 1.56 -> 1.575 s, 64K 6.46-6.49 -> 6.51-6.53 s (`results/gen_qs`). NLL identical, tool parity PASS, DET=1 det_check 4219/4219 + 5/5. Likely cause: real adjacent-row selections overlap much less than the synthetic rho=0.97 case, so unions are wide or blocks fall back. Not adopted; kept opt-in. Next check if revisited: capture real selections (capture/, section 6) and measure the union width.
