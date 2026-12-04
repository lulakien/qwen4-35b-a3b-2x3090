# Fused HyperConnection mix for decode / verify (`patches/hcfuse`), sm_86

`patches/hcfuse/` adds an opt-in fused path (`QWEN4_HCFUSE=1`) to `GatedResidual.mix()` and
`combine_and_mix()`. It applies only on sm_86, for 1 <= M <= 16 tokens, and only when both HC
projections carry **w8dense int8 weights** (`layer.weight` int8 + `layer.w8_scale`). Everything
else takes the stock code unchanged: M > 16, bf16 weights, LoRA-wrapped modules, and
`VLLM_BATCH_INVARIANT`.

It replaces the 4 kernels that follow the (combine+)RMSNorm:
w8 down+inject GEMV, `hc_silu`, w8 up GEMV and `hc_gate_mix`. They become **one Triton launch**.
`hc_combine_norm` / `grouped_gemma_rmsnorm` are untouched.

In a CUDA graph with the weights rotated out of L2:
- `combine_and_mix` goes from **15.1-15.8 µs to 11.6-12.3 µs** (1.25-1.30x);
- the 4-kernel core goes from 13.0-14.6 µs to 9.5-11.1 µs.

Outputs match the unfused w8dense chain bit for bit on 99.9-100% of elements. The error against an
fp64 reference is identical to the unfused chain's.

## Enable

```
OVERLAYS="skinny86 w8dense hcfuse ..."     # w8dense's QWEN4_W8 must include "hc" (it does by default)
```

- `mounts.txt` mounts the patched `hyperconnection.py` over the image file, and `hcfuse.py` at
  `/hcfuse/hcfuse.py`.
- `env` sets `QWEN4_HCFUSE=1`.
- `stock.sha256` / `stock.diff` are against `ref/vllm-image/models/qwen4_exp/nvidia/hyperconnection.py`.
- No other overlay mounts `hyperconnection.py`. pov's and dflash2's `model.py` call the same
  `mix` / `combine_and_mix` API.

## Design (`hcfuse.py`)

The grid is `G1 + G2` CTAs, with the down CTAs first.

**Down role** (`G1 = 9 tiles × SPLIT 16 = 144` CTAs, 8 KB of int8 weight each):
- Each CTA runs a split-K GEMV slice `[M, 32] × K 512` with tl.dot and BM 16, and stores an fp32
  partial.
- It then does `atomic_add(acq_rel)` on its tile counter.
- The last CTA of the tile sums the 16 partials in split order. It applies the per-channel scale
  and rounds to bf16. This is the tensor that F.linear / skinny86 materialize.
- It writes `silu(v / 4)` (= `hc_silu`) for the 256 low-rank columns, and `v` for the 4 injection
  columns.
- It resets the tile counter and bumps a "tiles done" counter (release).

**Up role** (`G2 = 2048 / 32 = 64` CTAs, 32 KB each). Each CTA owns 32 hidden columns for all
4 streams:
- First it issues its int8 up-weight rows, scales and `xn` slices. These do not depend on the down
  GEMV, so the 2.1 MB of up weights stream in **while the down GEMV runs**.
- Then it spins with `ld.acquire.gpu` until all 9 tiles are done, and loads the low-rank vector
  (`.cg`).
- Per stream s = 0..3 it computes `gate = bf16(low @ W_s^T * scale)` (= F.linear output) and
  `acc += sigmoid(gate) * xn_s`. Then `acc / 4`. This is `hc_gate_mix`'s formula and stream order.

**Safety:**
- No co-residency assumption. Down CTAs have the lowest block ids, so with in-order dispatch a
  spinning up CTA can never block a down CTA. The grid (208 CTAs at 164 regs × 128 threads,
  3 CTAs/SM) is fully resident anyway.
- The last up CTA to pass the wait (a depart counter) resets the done/depart counters.
- Counters are a persistent int32 buffer per (device, stream), one 128-byte line per counter. They
  are zero at every kernel boundary, as in skinny86's fused split-K.
- No host sync and no data-dependent allocation. Per-call `torch.empty` scratch comes from the graph
  pool.

**Determinism:**
- Every reduction runs in a fixed order and nothing uses float atomics, so results are bit-identical
  across calls, streams and graph replays.
- One launch config is used for all M <= 16, so a row's result does not depend on the batch size
  within the fused range.

`MODE 1/2` = the same two roles as two launches, with no in-kernel wait. It is kept as a cross-check
(`tune_hcfuse.py` asserts MODE 0 == MODE 1 bitwise) and runs ~2.5 µs slower.

## Tests (`test_hcfuse.py`, output in `patches/hcfuse/test_output.txt`)

The test uses real weights: layers 0/13/26/39 attn+mlp HC modules, the final mixer and the MTP
mixer, all from the W4A16 model dir. They are quantized with `w8_gemm.quantize`, exactly as
w8dense does.

**(a) Accuracy vs fp64** (same int8 weights, no intermediate rounding), M = 1..16, 10 modules:
- max |err| of `block_input`, fused / unfused: 1.106e-01 / 1.106e-01 at M=1 … 2.561e-01 / 2.561e-01
  at M=16;
- relative RMS 2.0-2.2e-3 for both;
- injection max |err| identical;
- fused == unfused bitwise on 99.92-100% of elements. Differences come only where the different
  split-K order flips a bf16 rounding of the down GEMV output.

**(b) Determinism** at M = 1, 3, 8, 16:
- 20 repeated calls are identical;
- 3 concurrent streams × 20 iterations are identical;
- a graph of a 10-mix data-dependent chain, replayed 20× (outputs zeroed between replays), equals
  eager bitwise.

**(c) Patched `GatedResidual`** (built with a 1-rank TP group, w8dense `apply`):
- `mix` and `combine_and_mix` take the fused path at M = 1, 3, 16 and fall back at M = 17;
- they match the stock path (max diff ≤ 1.6e-4 of max |value|, mostly exactly 0);
- `hidden_states` is unchanged;
- a bf16-weight module takes the stock path.

**(d) Timing**, µs per mix, CUDA graph, rotating the 8 decoder modules (35 MB > 6 MB L2). Run 1:

| M | unfused 4 kernels | fused (1 launch) | fused 2-launch | combine_and_mix stock | combine_and_mix fused | speedup |
|---|---|---|---|---|---|---|
| 1 | 12.06 | 8.92 | 11.38 | 13.93 | 10.86 | 1.28x |
| 2 | 12.24 | 8.96 | 11.41 | 15.18 | 11.68 | 1.30x |
| 3 | 13.25 | 9.90 | 12.29 | 15.20 | 11.90 | 1.28x |
| 4 | 13.18 | 9.93 | 12.27 | 15.18 | 11.93 | 1.27x |
| 8 | 13.85 | 10.29 | 12.48 | 15.66 | 12.26 | 1.28x |
| 12 | 14.67 | 10.69 | 12.81 | 15.26 | 11.78 | 1.30x |
| 16 | 13.54 | 10.32 | 12.52 | 15.39 | 12.30 | 1.25x |

The run-to-run spread is about ±0.5 µs. A second run gave combine_and_mix 15.09 → 11.62 at M=1 and
15.34 → 12.29 at M=16.

**Expected decode effect:** about 3.3-3.5 µs × 80 mixes ≈ 0.27 ms per verify pass. That is ~4% of
the 6.55 ms MTP-2 verifier step. The MTP drafter's 3 mixes per pass gain a little too. The
end-to-end A/B is still to be run by the integrator.

## Where the time goes / what did not work

Reference numbers on this GPU, in a CUDA graph:
- an empty kernel costs 0.7 µs;
- a pure read of 2.2 MB takes 4.3 µs;
- a pure read of 4.3 MB takes 6.5 µs, about 2 µs fixed plus ~950 GB/s marginal.

So the 6-8 µs target from the brief is near the floor of a single dependent mix and was not reached.

| item | time |
|---|---|
| fused, best config | 9.5 µs at M=1 |
| same kernel without the down→up wait (wrong results, timing only) | 8.7 µs |
| the dependency itself (last-CTA reduce → release → acquire → load low → dot → store) | ~0.8 µs |
| remaining gap to the pure read | per-role compute tail ≈ 1.3 µs each, partly overlapped |

Sweeps (`tune_hcfuse.py`):
- Up role: **per-stream dots with BH 32** (64 CTAs, 164 regs) was the biggest win.
  - One `[16, 4·BH]` dot followed by reshape/permute/split took 11.2 µs.
  - BH 16 pushes registers to 255 and gives 15+ µs.
- Down role: BN 32, BK 128, SPLIT 16, 4 stages was best (BN 16 or SPLIT 8/32 cost 0.5-2.5 µs).
- Did not help:
  - up CTAs reducing the split-K partials themselves instead of the last-CTA reduction: 19-25 µs;
  - gating the up role's weight loads until a fraction of down CTAs had finished: ±0.5 µs, worse
    at small M;
  - prefetching the whole down slice into registers: 255 regs, slower;
  - counters on separate lines plus load-based polling: neutral, but kept as the cleaner choice.

## Caveats for the integrator

- **Attributes read:**
  - `input_mix_weight_down_block_inject` (combine modules) or `input_mix_weight_down` (final / MTP
    mixers): `.weight` int8 `[272 | 256, 8192]` contiguous, plus `.w8_scale` fp32 `[N]`;
  - `input_mix_weight_up`: `.weight` int8 `[8192, 256]`, plus `.w8_scale`;
  - `hc_count` must be 4. Rank is a power of 2 (256) and n_inj ≤ 16.
- Within this kernel the eligibility check runs on every call (cheap Python, nothing under a CUDA
  graph). The model runs eagerly with CUDA graphs (no `@support_torch_compile` on Qwen4Exp), so the
  Python M check is safe. If torch.compile is ever enabled for this model, wrap `hc_mix` in a
  custom op first.
- The injection is now a contiguous `[M, 4]` tensor instead of a strided view of the `[M, 272]` GEMV
  output. `hc_combine` / `hc_combine_norm` only require `stride(1) == 1`.
- The spin-wait is safe under in-order CTA dispatch (always true on current NVIDIA hardware and
  drivers). Under MPS / green contexts with very few SMs the grid would still make progress for the
  same reason. Nothing else on the stream can deadlock it, because no other kernel depends on it.
- Decode only (M ≤ 16). DFlash2 verify at 8 tokens × several streams (> 16 tokens) and prefill use
  the stock path.
- Not done:
  - folding `hc_combine_norm` into the kernel (a third role; `xn` would come from the norm CTAs).
    It could save another ~1.5-2 µs per mix (the norm launch plus its DRAM latency), but it needs
    every `hc_combine_norm` variant (no injection, `GatedSharedMoEOutput`) replicated;
  - a bf16-weight version.
