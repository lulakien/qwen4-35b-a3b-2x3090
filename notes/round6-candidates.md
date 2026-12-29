# Round 6 candidates (2026-12-09): outside audit, checked against traces and a first A/B

An outside audit (Gemini) of `3240bd3` proposed the list below. Each item was checked against the round-5 traces
(`results/profile/decode_gen5_pf_rank0`, `decode_agt5_code_rank0`, `prefill_split_all2_rank1`), the code, and
`results/final5_general/telemetry.csv`. Three env-only items were A/B'd on the general profile
(`experiments/matrices/matrix_r6env.txt`, `results/gen_r6_*`, short + 64K contexts). Its savings estimates are its
own; round-5 estimates came in smaller than predicted, so treat its stacked totals (~450 tok/s code general,
~630 agent) as optimistic.

## Status at a glance

| item | verdict | evidence / next step |
|---|---|---|
| Power split 265 W (GPU0) / 295 W (GPU1) | **try** | telemetry below; needs `nvidia-powercap.service` edit (sudo) |
| Q1 smaller draft vocab (`QWEN4_DRAFT_VOCAB_K`) | **promising** | 48K: -1.8% step, NLL same; repeat + agent run before adopting |
| Q2 tune DFlash2 int8 body shapes | real, small | ~40 us/agent step (~0.5%) |
| Q3 `QWEN4_MOEFAST_DETALIGN=0` at `DET=0` | **dropped** | no step or TTFT gain |
| Q4 int8/uint8 in hostll/cear (PLE all-reduce) | real, small | ~31 us/decode step (~0.5%), ~6 ms per 24K prefill |
| Q4b drop second fence in `hostar_kernel` | low priority | that fence publishes the flag; removal may add latency |
| Q4c Marlin GEMM2 `use_atomic_add` at `DET=0` | untested | changes summation order only; A/B step time |
| D1 GDN deferred state commit | already roadmap #3 | largest decode item left on agent (~0.4 ms/step) |
| D2 LL64/LL128 host all-reduce for 16-64 KB | untested | agent's 32 KB all-reduces: 92 x 11.5 us = 1.06 ms/step |
| D3 vocab-parallel target sampling | already roadmap #4 | ~0.1 ms general / ~0.25 ms agent |
| D4 fold `hc_combine_norm` into hcfuse | already roadmap #4 | ~0.15 ms/step, deferred in round 5 (cross-CTA RMS) |
| D5 replicate the DFlash2 body (TP=1 drafter) | untested | removes ~10 drafter all-reduces/step; ~375 MB int8 per GPU |
| D6 fuse GDN `in_proj_ba` into `in_proj_qkvz`, wave-aligned W8 GEMV | untested | qkvz 642 GB/s, out_proj 505 GB/s vs ~870 roof |
| P1 sm_86 `hc_up_gate_mix_triton` + fuse `ce.finish` add | needs work | Triton kernel gated off only by capability, but needs BF16 `w_up` (w8dense makes it int8) |
| P1b cache dequantized weights across the 2 split parts | untested | `_dequant_kernel` 30 ms/24K, weights dequantized twice per layer |
| P1c split parts on a 128-token grid | untested | part 1 M=3,776 is not a multiple of 128 |
| P2 W8A8 prefill (int8 activations) | **opt-in only** | changes numerics (activation quant); never default |

## Power split (GPU1 is power-limited, not thermal)

`results/final5_general/telemetry.csv`, all 229 heavy samples (both cards at the 280 W cap):

| | SM clock | power | temp |
|---|---|---|---|
| GPU0 (`01:00.0`) | 1,552 MHz | 276 W | 70.1 C |
| GPU1 (`02:00.0`) | 1,466 MHz (-5.6%) | 277 W | 66.0 C |

GPU1 reaches the cap at a lower clock while 4 C cooler: a less efficient chip, not hot air. GPU0 is the hotter
card (probably the top one, breathing GPU1's exhaust), so moving watts from GPU0 to GPU1 helps on both counts. Rank
1 is the prefill critical path (`notes/attn-split.md`: 94.5% busy, rank 0 waits 212 ms per 24K), so equal clocks
should give ~3% prefill at the same 560 W total (so no extra case/DIMM heat). Decode is bandwidth/overhead-bound and
should not move.

How to test: the cap is set by `/etc/systemd/system/nvidia-powercap.service` (`nvidia-smi -i 0,1 -pl ${WATT}`,
re-asserted every 10 min by `nvidia-powercap.timer`), so a manual `-pl` is undone. Edit it to two lines
(`-i 0 -pl 265`, `-i 1 -pl 295`), `daemon-reload` + restart, keep `~/ai/bench/run-unc-tune.sh`'s `EXPECT_CAP` in
sync, then run a full suite and compare 64K/131K cold TTFT and the GPU0/GPU1 clock gap in `telemetry.csv`.
Not 320-350 W: 350 W was tried on 2026-10-16 (decode +1.4%, DIMMs near their 55 C flag) and rejected.

## Q1: draft vocabulary size (A/B, general MTP-2)

| | step ms, prose / code greedy | tok/s prose / code greedy | AL sampled prose / code | 64K cold TTFT | NLL |
|---|---|---|---|---|---|
| `gen_r6_base` (96K) | 6.600 / 6.639 | 310 / 412 | 2.004 / 2.594 | 6.02 s | 0.9859 |
| `gen_r6_base2` (96K) | 6.626 / 6.690 | 303 / 398 | 1.965 / 2.644 | 6.11 s | 0.9859 |
| `gen_r6_vk64` (64K) | 6.527 / 6.580 | 300 / 419 | 1.962 / 2.634 | 6.09 s | 0.9859 |
| `gen_r6_vk48` (48K) | **6.497 / 6.543** | 317 / 411 | 1.981 / 2.560 | 6.12 s | 0.9859 |

48K saves ~0.12 ms/step (-1.8%), 64K ~0.07 ms. Held-out coverage: 99.25% prose / 99.08% code at 48K, 99.76% /
99.60% at 64K (`notes/speed-round5.md`). Acceptance moved within run-to-run noise; tool parity PASS. Next: a
repeat ABBA, plus the agent profile (DFlash2 uses the same head for its top-16 candidates), before changing the
default. Output is unchanged at any K (the target verifies with its own full head).

## Q3: det_align off when DET=0 (dropped)

`gen_r6_noda` (`QWEN4_MOEFAST_DETALIGN=0`): step 6.629 / 6.671 ms (no change), 64K cold TTFT 6.09 s vs 6.02-6.11
for the baselines. The trace shows `_det_align_kernel` at 16 ms per 24K prefill vs ~6 ms for the stock op, but it
does not show up end to end. Keep the default.

## Q2 / Q4 details

- Q2: `plans_w8_sm86.json` has no plans for the DFlash2 body shapes (`fc` 2048x10240, 5x `down_proj` 2048x3072,
  5x `o_proj` 2048x1024, `hidden_projection` 256x2048); they run the generic `_w8_kernel` (12 calls, ~125 us per
  agent step). Add them to `tune_skinny86.py --w8`.
- Q4: layer-2 PLE all-reduces `embeddings.view(torch.int8)`, which is not in hostll/cear's dtype list and goes to
  `ncclDevKernel_AllReduce_u8_RING` (57 calls / 1.79 ms in the general decode trace, 4 calls / 6.35 ms in a 24K
  prefill). Adding int8/uint8 sum (one side is zero, so bit-exact) should cut it to ~7 us.

## Order to try

1. Power split (needs Eren's sudo), Q1 repeat + agent, Q2.
2. Q4, D2, D5, D4.
3. D1 (biggest agent decode item), P1b, P1c, then P1.

## "cutlass" in the kernel name (2026-12-29, dropped)

ptxas schedules a kernel differently when its name contains "cutlass" (maknee.github.io, 2025-12). Tested by renaming
every Triton kernel in the server (a patched `triton/runtime/jit.py`: prefix on the last name component, because the
code generator drops everything before the last dot, and a salt in the cache key, because the disk cache ignores the
name). Machine code changed; per-kernel times from traces of both ranks (`scripts/kernel_compare.py`):

- decode step 6.60 -> 6.67 ms (general), 8.60 -> 8.75 ms (agent); no kernel wins on both ranks; `_gdn_mtp_update_kernel`
  +9% (M=3) / +14% (M=8), `_skinny_kernel` [64x2] +3% / +16%.
- 24K prefill 1,970 -> 2,000 ms: `_qsa_sparse_paged_gqa_splitk_kernel` +13%, `merge_16x16_to_64x64_inverse_kernel` +11%;
  only `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` wins (-7 / -9%, 2 ms per 24K = 0.1%), not worth patching Triton.
- An A/A pair (rename not applied by mistake) showed +-4% per-kernel noise, one kernel 14%: check that the name really
  changed in the trace before believing such a comparison.
