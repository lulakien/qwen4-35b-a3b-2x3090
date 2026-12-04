# QSA sparse attention on sm_86 (2x RTX 3090): config study, benchmark, tuning overlay

Scope: `_qsa_sparse_paged_gqa_splitk_kernel` (the prefill/decode sparse GQA kernel) on the served
TP2 geometry — 8 query heads, 1 KV head, head_dim 256, page 16, compress ratio 4, indexer budget 2048
tokens (= top-512 compressed blocks), bf16 paged KV cache. Code is
`ref/vllm-image/models/qwen4_exp/nvidia/ops/qsa.py` (= `…/vllm/models/qwen4_exp/nvidia/ops/qsa.py`),
called from `nvidia/qsa.py:698-720` (`Qwen4ExpQSAImpl.attend`). On sm_86 this kernel is the only QSA
attention kernel: `qsa_fp8.use_fp8_decode_kernel` needs sm_100, and the FlashInfer prefill path needs
capability family 100, so bf16 split-K is prefill *and* decode.

## 1. How the launch config is chosen

`_select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8)` (`ops/qsa.py:658`)
returns `(BLOCK_N, num_warps, num_tiles, num_splits)`:

* key: `base_programs = num_rows * num_kv_heads` (num_rows = rows in this call = chunk tokens for
  prefill, decode tokens for decode; 1 KV head per rank ⇒ bp = rows);
* `num_columns = selection_width = block_topk*compress_ratio + compress_ratio - 1 = 512*4+3 = 2051`,
  `num_tiles = cdiv(2051, BLOCK_N)`, `num_splits = min(target_splits, num_tiles)`;
* `use_prefill_config = max_query_len > max_decode_query_len` (`nvidia/qsa.py:1113`) — True for a real
  prefill, False for decode and for CUDA-graph capture (capture uses the uniform decode length);
* launcher (`_qsa_sparse_paged_splitk`): grid `(rows, 1, num_splits)`, `num_stages=2` hardcoded,
  `num_warps` from the table, `launch_pdl = splits > 1 and is_arch_support_pdl()` = **False on sm_86**;
  `splits > 1` also launches `_qsa_merge_splitk_kernel` (fixed `num_warps=2`).

sm_86 has **no table of its own**: only sm_120, sm_90 and sm_100 dispatch to their own entries, and the
`_is_sm80()` fp8 special case is A100-only, so every sm_86 call uses the default table "tuned on GB300"
(148 SMs). What that means in the profiled runs (grids/regs/smem read from the traces):

| call in the trace | bp | stock config | smem | occupancy |
|---|---|---|---|---|
| prefill 1088-token chunk (143 calls) | 1088 | BLOCK_N=64, 2 warps, 1 split | 70,656 B | **1 CTA/SM**, 2 warps/SM, 188 regs |
| prefill 1935-token chunk (11 calls) | 1935 | BLOCK_N=64, 2 warps, 1 split | 70,656 B | 1 CTA/SM, 2 warps/SM |
| 4096-token chunk (bp > 2048, prefill) | 4096 | BLOCK_N=32, **1 warp**, 1 split | ~37 KB | 2 CTA/SM, 2 warps/SM |
| decode/verify ≤ 24 rows (e.g. 2 rows) | 2 | BLOCK_N=32, 4 warps, **64 splits** | 37,632 B | 2 CTA/SM + 64-way merge |

The KV page is `cache_config.block_size = 16` (the backend requires `MultipleOf(16)`; the trace's
`PAGE_SIZE=16`), and `TOPK = 2051` caps every row at 2048 selected tokens, so 16K/64K/128K contexts run
the *identical* instruction stream — only which pages are touched changes.

## 2. Is that sensible for an 82-SM, 100 KB-smem Ampere part? No.

The kernel is a bandwidth/occupancy problem, not a tensor-core one: each query row streams
`min(seq_len,2048)` K/V tokens (1 KB each: 2×256 bf16) through one CTA, i.e. 2 KB per query token per
layer, with M=8 (group size) dots. Per-tile smem is `2 * BLOCK_N * 256 * 2 B` for K+V (plus 4 KB of Q):

* `BLOCK_N=64` → 70 KB ⇒ exactly **one** CTA per SM; with the table's 2 warps that is 2 warps of latency
  hiding per SM (of 48 slots) and the 1088 CTAs run as 13.3 sequential waves;
* `BLOCK_N=32` → 37 KB ⇒ 2 CTAs/SM (the bp>2048 entry wastes this with **1 warp**);
* `BLOCK_N=16` → 20 KB ⇒ 4 CTAs/SM; with 4 warps that is 16 resident warps/SM.

Measured consequence: for a 1088-token chunk at 16K context the kernel moves 2.23 GB of selected K/V in
1.56-1.75 ms ≈ 1.3-1.4 TB/s. That is above DRAM peak (936 GB/s; the selection overlaps heavily across
rows, so L2 absorbs a good part) but well below what more resident warps can pull. It also means
split-K is pure overhead for prefill (1088 CTAs already fill 82 SMs 13×) and the 64-way split only
makes sense for decode, where rows×splits must reach the SM count — but even there 32 splits with 16-wide
tiles wins from 5 rows up (§4).

## 3. Microbenchmark

`patches/qsa86/bench_qsa.py` calls the image's own Triton kernels through the same wrapper arguments as
`nvidia/qsa.py` (`qsa_sparse_paged_attention` for the calibration run, then the split-K + merge pair
directly so `BLOCK_N/num_warps/num_splits/num_stages/merge num_warps` can be swept). Inputs: one request,
`[pages, 1, 16, 2*256]` bf16 cache with the real page stride (key stride(1)=512), a random
logical→physical page permutation in a 16384-wide block table (the server's `max_model_len/16`), per-row
`positions` ending at the context, and 512 **distinct ascending** compressed block ids per row drawn from
the row's visible range (production `persistent_topk` order), random bf16 Q and gate.

* timing: CUDA-graph replay, one replay of **every** config per outer iteration (interleaved, so clock or
  neighbour drift hits all configs alike), median of 25 iterations; decode uses 10 back-to-back replays
  inside the graph to amortise launch (~1-2 µs) and is L2-hot (see caveat in §4);
* `--flush 1` zeroes a 32 MB buffer before each replay for a cold-L2 number;
* numerics: `torch.equal` against the image's own wrapper for the stock config (bit-exact) plus an exact
  fp32 torch reference of the same selection (softmax over the expanded token list, bf16 P rounding
  subtracted) for both stock and tuned configs;
* run: `flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=1"' -v $PWD/patches/qsa86:/k
  --entrypoint python3 $IMAGE /k/bench_qsa.py --mode prefill --rows 1088,2048,4096 --ctx
  16384,65536,131072 --configs auto,16/2,16/4,32/4,32/1,64/8`. JSONs are in `patches/qsa86/out/`.

Sanity: stock via the parameterised launcher is `torch.equal` to the wrapper, and both reproduce the
profile's shape (1.75 ms for 1088 rows @16K vs the trace's 1.56 ms average). Selection locality is not the
difference: `--pattern window` (one contiguous top-k window per row, maximal reuse) gives 1.743 ms stock
and the same ratios (1.28x @1088, 1.33x @2048), so the trace's lower average is clocks/overlap, not L2.

## 4. Stock vs tuned

Prefill, median ms (interleaved, no flush; `auto` = stock dispatch, tuned = BLOCK_N=16, 1 split, 4 warps):

| chunk rows | ctx | stock | tuned | speedup |
|---|---|---|---|---|
| 1088 | 16K | 1.769 | **1.390** | 1.27x |
| 1088 | 64K | 1.772 | **1.361** | 1.30x |
| 1088 | 128K | 1.765 | **1.367** | 1.29x |
| 1935 | 16K | 3.116 | **2.318** | 1.34x |
| 2048 | 16K | 3.265 | **2.461** | 1.33x |
| 2048 | 64K | 3.289 | **2.408** | 1.37x |
| 2048 | 128K | 3.293 | **2.446** | 1.35x |
| 4096 | 16K | 5.734 | **4.756** | 1.21x |
| 4096 | 64K | 5.834 | **4.699** | 1.24x |
| 4096 | 128K | 5.827 | **4.833** | 1.21x |

`--pattern window` (clustered selection): 1088@16K 1.743→1.364 (1.28x), 2048@16K 3.223→2.417 (1.33x).

Cold L2 (`--flush 1`, 32 MB write between calls): 1088@16K 1.775→1.383 (1.28x), 2048@16K 3.295→2.465
(1.34x), 1088@128K 1.788→1.378 (1.30x), 2048@128K 3.335→2.460 (1.36x) — the win is not an L2 artefact.
Split-K does not pay for prefill: at 1088 rows splits=1/2/4 land within 4% of each other (the extra CTAs
cut the 13.3-wave tail but the 34-56 µs merge takes the gain back), and at 2048/4096 rows splits=1 is
1.8-2.7% faster; run-to-run drift is ~8%, so all of this is inside noise — splits=1 is chosen because it
also drops a launch. `num_stages` 1/2/3 are within noise (the dynamic-trip loop is not pipelined: 70 KB of smem at `BLOCK_N=64` is single
buffered); `num_warps=8` is 12% *slower* than 4; `BLOCK_N=8` cannot compile (dot K=8 < 16).
Second best is `BLOCK_N=32`/4 warps (1.10-1.24x); `BLOCK_N=64`/8 warps is stock-level or worse.

Decode/verify, median µs including the merge (10 in-graph replays, L2-hot; the trace's per-kernel mean for
2 rows = batch 1 with MTP k=1 is 4.9 µs split-K + 3.4 µs merge = 8.3 µs, i.e. these numbers carry ~2-4 µs
of inter-kernel gap and are for ranking, not absolute):

| rows | stock (32/4/64) | tuned | best config | speedup |
|---|---|---|---|---|
| 1 | **8.8** | 11.6 | stock | — |
| 2 | **11.1** | 13.0 | stock | — |
| 3 | **13.3** | 14.8 | stock | — |
| 4 | **15.1** | 15.1 | tie | 1.00x |
| 5 | 16.2 | **15.1** | 16/32/4 | 1.08x |
| 6 | 18.6 | **16.9** | 16/32/4 | 1.10x |
| 8 | 23.5 | **19.6** | 16/32/4 | 1.20x |
| 12 | 35.0 | **27.0** | 16/32/4 | 1.30x |
| 16 | 47.5 | **32.1** | 16/32/4 | 1.48x |
| 24 | 70.1 | **47.7** | 16/32/4 | 1.47x |

The decode gain is all in the merge: 64 splits cost 4.6 µs of merge at 8 rows, 13.2 µs at 16 and 18.9 µs
at 24 (the merge grid is `rows × 8 heads` CTAs, each reading `NUM_SPLITS × 256` fp32); 32 splits halve it
while 32 CTAs/row still fill the SMs. ≤4 rows stays on the stock 64-way split (the best at 1-3 rows).

Numerics, 1088 rows @16K, tuned vs stock over all 1,088×8×256 outputs: **max abs 9.77e-4** (= 1 bf16 ulp
for |x| ∈ [0.25,0.5)), max rel 0.073 on values clamped at 1e-3, `torch.equal` False (`ndiff` 14.8% of
elements, all 1 ulp — different fp32 accumulation order per tile). Against the fp32 reference both stock
and tuned give max abs **4.88e-4** (the kernel's own bf16 rounding), so the tuned config is exactly as
accurate; the same holds at 2048/4096 rows and at 64K/128K (`max abs` 2.4e-4-9.8e-4).

## 5. Overlay `patches/qsa86/` (only because it wins)

`qsa.py` = the image file + 3 additive hunks (`import os`; `_is_sm86()`; `_select_sm86_config()` and one
dispatch branch in `_select_config`), gated on `QWEN4_QSA86=1` **and** capability (8,6):

* prefill (`use_prefill_config`, bp > 512): `BLOCK_N=16, 1 split, 4 warps`;
* decode/verify 5-24 rows: `BLOCK_N=16, 32 splits, 4 warps`;
* everything else (≤4 decode rows, 25-512 rows, tiny prefills, fp8 byte-decode): `None` = stock table.

`mounts.txt` binds it over the image file, `env` sets `QWEN4_QSA86=1`, `stock.sha256`
(`2ea1f431…f13cc046`) pins the image file, `stock.diff` is the whole change. Enable with
`OVERLAYS=qsa86 launch/serve.sh`. Verified in-image: with the env unset all 65,536
`(rows 1..8192, kv_heads 1/2, prefill, fp8)` dispatch decisions are identical to the image's; with it set,
the wrapper's output is `torch.equal` to an explicit (16,1,4) launch and the dispatch table is the one
above (`patches/qsa86/test_qsa86.py`).

Expected effect on the profiled 16K cold prefill: split-K totals 255.6 ms there (143×1088-row calls =
223.3 ms, 11×1935-row = 32.0 ms); at the measured ratios that becomes 199.5 ms, i.e. **-56 ms (-2.6%) of
the 2.19 s prefill**, -21% to -34% of the QSA kernel itself. Decode: ~0 at batch 1-2, up to 220 µs/step at
24 rows (10 layers × 22 µs of merge).

## 6. Other QSA-related time in the traces (unchanged, for the record)

Prefill trace: `_qsa_mqa_paged_prefill_kernel` (indexer scores) 12.27 ms / 154 calls = 79.7 µs, grid
`(1, 17, 2-4)`, 90,112 B smem, 255 regs — also a GB300-tuned config (`TILE_R=64, BLOCK_N=64, K_TILES=16,
4 warps`, `ops/qsa_indexer.py:_prefill_logits`) but only 0.6% of the trace; `_qsa_prepare_kernel` 4.7 ms;
`persistent_topk` kernel 11.5 ms; merge 0.1 ms (only the 25 decode-shaped calls).
Decode trace: per step ≈ split-K 49 µs + prepare 36 + merge 34 + indexer uniform 26 + top-k 17 ≈ 163 µs
over 10 QSA layers (1.7% of a 9.7 ms step). The next real lever on the attention kernel itself would be a
multi-row CTA (share a selected K/V tile across 8-16 query rows, cutting the 2 KB/token/layer DRAM
traffic ~10x), which is a new kernel, not a config.

Files: `patches/qsa86/{bench_qsa.py,test_qsa86.py,qsa.py,mounts.txt,env,stock.diff,stock.sha256,out/}`.
