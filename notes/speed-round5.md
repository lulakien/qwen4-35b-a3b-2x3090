# Speed round 5 (2026-12-05, overnight): decode census and lossless decode changes

**Summary.** Round 4 (`results/full4_*`) -> round 5 (`results/final5_*`), all defaults on via the overlays' env files:

| | general | agent |
|---|---|---|
| decode step, prose / code greedy | 7.17 / 7.22 -> **6.65 / 6.71 ms** (-7%) | 8.91 / 9.00 -> **8.53 / 8.59 ms** (-4%) |
| 1 stream tok/s, prose / code greedy | 274 / 343 -> **303 / 382** | 249 / 513 -> **256 / 546** |
| cold TTFT 16K / 64K / 262K | 1.56 / 6.46 / 29 -> **1.48 / 6.15 / 27.9 s** | 1.52 / 6.29 / - -> **1.43 / 5.95 / 26.7 s** |
| KV pool | 609,334 -> 621,341 | 562,006 -> 573,322 |

Gates: NLL 0.9859 / 0.9828 (unchanged), tool parity PASS, needles 3/3 at 16K-250K on both profiles, `DET=1` bitwise
4219/4219 prefill + 5/5 decodes on both (`det6_gen`, `det6_agt`). Sources of the gain: trimmed draft vocabulary,
`1x2048` gate plan + aligned draft slices, HC weight L2 prefetch, copy-engine logits gather (this file), and the
prefill attention split (`notes/attn-split.md`). The DFlash2 drafter fine-tune ran end to end but gave no
measurable acceptance gain (`notes/drafter-finetune-runbook.md` section 8).

Same rules as round 4 (`notes/speed-round4.md`): only changes that keep the target model's outputs (kernel
summation order at most) or touch draft proposals only. Method: `scripts/matrix.sh` back-to-back boots,
`scripts/steptime.py` for the decode step time, `scripts/table.py` for tok/s and acceptance.

## Where a decode step goes now (fresh traces, `scripts/prof_decode.sh`)

`results/profile/decode_gen5_prose_rank0.*` (general, MTP-2, prose) and `decode_agt5_code_rank0.*` (agent,
DFlash2 k=7, code). Per step, using the target-logits all-gather (once per step) as the step marker
(`scripts/step_gaps.py` splits by idle gaps instead):

| | general | agent |
|---|---|---|
| step cycle | 7.21 ms | 8.96 ms |
| GPU busy (union of streams) | 7.09 ms (98%) | 8.86 ms (99%) |

Decode is GPU-bound: host gaps are ~0.1-0.3 ms per step. The kernel time (general, per step):

| kernel | ms/step | note |
|---|---|---|
| `_skinny_kernel` (w8dense GEMVs) | 1.95 | GDN in_proj 6144x2048 at 650 GB/s; the small ones are latency-bound (4.5-5.6 us for 0.07-1 MB) |
| Marlin MoE | 1.28 | |
| `_hc_mix_kernel` (hcfuse) | 0.87 | 84 mixes x 10.4 us for 4.3 MB of int8 weights each |
| `hostll_kernel` (all-reduce) | 0.61 | 87 x 7.0 us |
| `_w8_kernel` [1940] = MTP draft lm_head (int8 copy) | 0.59 | 2 passes x 293 us, at the bandwidth roof |
| target lm_head (bf16, cuBLAS) | 0.58 | 508 MB at 873 GB/s: at the roof |
| `dot_kernel` + `reduce_1Block` (shared-expert gate, aux stream) | 0.53 | overlapped with Marlin |
| NCCL all-gather of the target logits | 0.15 | eager (not in the graph); 0.34 ms on agent |

Agent: the all-reduces take the raw `hostar` path (32 KB messages, 92 x 11.6 us = 1.06 ms), the DFlash2 draft
head (full vocab, int8) 0.30 ms, the GDN MTP state update 0.45 ms (15 us per layer: it writes one fp32 state
copy per draft position, 1 MB per token per layer).

## Trimmed draft vocabulary (`draftw8` [draft-vocab], `QWEN4_DRAFT_VOCAB`)

Both drafters scored the full 248K vocabulary through an int8 copy of the lm_head (vocab-parallel, then a
gather). Now they score only the most frequent tokens: `tools/draft_vocab.py` ranks token ids by frequency in
assistant-style text (UltraChat answers, CodeFeedback answers, Turkish Wikipedia; 63M tokens), and the overlay
keeps the top K plus all 33 added/special tokens. The rows are split evenly over the TP ranks (each scores its
slice, int8 W8A16 GEMV), and only the slice logits (MTP) or top-k pairs (DFlash2) are gathered. Tokens outside
the set are never proposed; the target still verifies every token with its own bf16 head, so outputs are
unchanged (NLL identical, tool parity PASS).

Held-out coverage of the ranking (share of tokens inside the top-K set):

| domain | 32K | 48K | 64K | 96K |
|---|---|---|---|---|
| prose (UltraChat) | 97.83% | 99.25% | 99.76% | 99.97% |
| code (CodeFeedback) | 97.92% | 99.08% | 99.60% | 99.95% |
| Turkish (Wikipedia) | 97.52% | 98.88% | 99.50% | 99.92% |

K = 96K (default): 49K rows per rank, ~56 us per draft pass instead of 293 us + a 50 us gather.

| general (MTP-2) | step ms prose/code greedy | tok/s prose/code greedy | sampled | AL prose/code (sampled) | c4 prose/code |
|---|---|---|---|---|---|
| before (`gen_b5`) | 7.176 / 7.233 | 281 / 346 | 272 / 340 | 1.973 / 2.485 | 692 / 899 |
| draft vocab 96K (`gen_dv96`) | 6.801 / 6.953 | 294 / 373 | 281 / 353 | 1.962 / 2.481 | 715 / 946 |
| + local argmax (`gen_dv96la`) | 6.888 / 7.009 | | | | |
| 64K + local argmax (`gen_dv64la`) | 6.771 / 6.841 | | | | |

The local-argmax variant (`LOCAL_ARGMAX=1`: argmax per slice, gather value/index pairs) is slower than gathering
the slice logits. The memory for the head is built in int8 pieces (rows are quantized where they live), so the
profiling pass that sizes the KV cache sees a small peak; the full-vocab int8 draft copy is no longer built.

Agent (DFlash2 k=7): the same head for the drafter's top-16 candidates (`topk_ids`: top-k per slice, then the
pairs are gathered and reduced). Step time 8.94 -> 8.67-8.72 ms prose greedy, 8.94-9.01 -> 8.75-8.76 code greedy
(`agt_b5`/`agt_b5r` vs `agt_dv96`/`agt_dv96r`/`agt_dvb`). Acceptance: the first pair suggested a prose drop
(greedy AL 2.16 -> 2.00) but the repeat pair was 2.24 vs 2.21 and code 4.57 vs 4.56: DFlash2 acceptance moves
that much from run to run, and there is no systematic loss. KV pool with the int8-piece build: general 620,340
tokens (was 609,334), agent 573,322 (was 562,006), since the full-vocab int8 draft copy (254 MB/rank) is gone.

Two follow-ups found in a trace with the draft vocab on (`decode_gen5_pf_rank0`): (1) the per-rank slice was
49,169 tokens = 98,338 bytes, not a multiple of 16, so the host all-gather refused it and every draft pass gathered
through NCCL (63 us, twice per step); slices are now a multiple of 8 tokens and take the host path. (2) The
shared-expert gate (`expert_gate`, 2048 -> 1, bf16, on the shared-expert side stream) ran as cuBLAS
`dot_kernel` + `reduce_1Block` (9.5 + 3.4 us per layer in the server, ~3 us alone); `plans_sm86.json` now has a
`1x2048` skinny plan (2.2-2.4 us alone, tuned with `tune_skinny86.py`). Together: `gen_dvb2` 6.829 / 6.880 ms
vs `gen_dvb` 6.836 / 6.970 (prose / code greedy), `agt_dvb2` 8.651 / 8.708 vs 8.718 / 8.723.

## HC weight prefetch from the all-reduce (`hostll` `HOSTAR_PF_BLOCKS` + `hcfuse` `QWEN4_HC_PREFETCH`)

Each fused HC mix learns which fused mix runs after it and arms an L2 prefetch of that mix's int8 weights
(272x8192 + 8192x256 = 4.3 MB); the next host all-reduce launches extra CTAs that issue one
`prefetch.global.L2` per 128-byte line while the all-reduce waits on PCIe. A hint only: a wrong guess costs
bandwidth, never correctness (`patches/hostll/test_prefetch.py`: bit-exact, same all-reduce latency alone).

First try (no delay): the mix got faster (10.3 -> 8.6 us, the L2-warm number) but the all-reduce got slower by
as much (7.0 -> 8.8 us): its own loads and host-memory stores queued behind 34K prefetches. With the prefetch
CTAs sleeping 1.5 us first (`HOSTAR_PF_DELAY_NS=1500`, compiled in), the all-reduce's traffic goes first:

| step ms, prose / code greedy (sampled) | general | agent |
|---|---|---|
| no prefetch (`gen_dvb2` / `agt_dvb2`) | 6.829 / 6.880 (6.907 / 6.951) | 8.651 / 8.708 (8.741 / 8.830) |
| 32 CTAs, 1.5 us delay (`gen_pfd`, repeat `gen_pfd_r`; `agt_pfd`) | 6.696 / 6.744, 6.687 / 6.729 | 8.566 / 8.638 (8.653 / 8.769) |
| **16 CTAs, 1.5 us (`gen_pfd16`, default)** | **6.671 / 6.724 (6.736 / 6.793)** | |
| 32 CTAs, 0.7 us (`gen_pfd700`) | 6.712 / 6.771 | |
| 32 CTAs, 3 us (`gen_pfd3k`; `agt_pfd3k`) | 6.719 / 6.762 | 8.582 / 8.739 |
| 32 CTAs, 5 us (`agt_pfd5k`) | | 8.612 / 8.655 |

-2.3% on general, -1.0% on agent (whose 32 KB all-reduces take the raw path, where the prefetch CTAs have less
idle time to hide in). Defaults since 04:03: `HOSTAR_PF_BLOCKS=16`, `HOSTAR_PF_DELAY_NS=1500` (`patches/hostll/env`),
`QWEN4_HC_PREFETCH=1` (`patches/hcfuse/env`).

## Copy-engine all-gather of the target logits (`VLLM_CE_ALLGATHER=1`, default since 04:52)

The target logits are gathered eagerly (outside the CUDA graph) once per step: [3, 124160] bf16 = 745 KB per rank
on general, [8, 124160] = 1.99 MB on agent, above the host all-gather's 512 KB cap, so NCCL ran them. The gather
now goes through the same copy-engine pieces, host slots and counters as the prefill all-reduce (`cear.py`; the
copy in `pov/cear.py` is the one loaded, since `pov` replaces `hostar_ce`'s file). Pure copies: bit-identical.
`patches/pov/test_ceag.py`: torch.equal vs NCCL at 1-16 rows, 300 mixed gathers / split all-reduces / plain
all-reduces PASS; 116 vs 152 us at 745 KB, 249 vs 328 us at 1.99 MB (the piece size made no difference).

| step ms, ABBA | prose greedy | prose sampled | code greedy | code sampled |
|---|---|---|---|---|
| general NCCL (`gen_ceag5_b`, `gen_ceag5_b2`) | 6.666, 6.691 | 6.734, 6.757 | 6.690, 6.729 | 6.754, 6.801 |
| general ceAG (`gen_ceag5`, `gen_ceag5_2`) | 6.628, 6.641 | 6.689, 6.708 | 6.672, 6.697 | 6.744, 6.752 |
| agent NCCL (`agt_ceag5_b`) | 8.579 | 8.686 | 8.616 | 8.752 |
| agent ceAG (`agt_ceag5`) | 8.540 | 8.598 | 8.542 | 8.638 |

NLL identical to every digit (0.98589 general, 0.98279 agent), tool parity PASS.

## Determinism with the new defaults

`det5_gen` (general profile with all three defaults above, `DET=1`, `scripts/matrix.sh` with `DETCHECK=1`):
prefill 4219/4219 positions bitwise equal over 3 runs, decode 5/5 sequences equal with 1280/1280 logprobs bitwise.
The draft vocabulary, the prefetch CTAs and the `1x2048` gate plan leave batch-1 determinism intact.

## hostll: separate sequence counters for the LL path (latent hang), and the 32 KB question

The LL all-reduce shared its per-CTA sequence counters with the raw `hostar` path, which launches a different
number of CTAs (LL 8, raw 4). After an odd number of raw calls, LL CTAs 0-3 and 4-7 had different double-buffer
parities; two back-to-back LL calls of different sizes (e.g. a 1-token draft all-reduce then a 3-token verify
one) map a given word to CTAs of different groups, so call k+1 could write a word in the same parity slot the
peer was still polling for call k — the peer then waits for a flag that never comes (a hang, not wrong data).
The LL path now has its own counters (`ll_seq`) and a fixed CTA count, so every LL CTA has the same parity in
every call. `patches/hostll/test_ll_sweep.py` adds a stress graph (2,000 replays of LL calls of mixed sizes with
odd numbers of raw calls in between): PASS; all sizes bit-exact vs NCCL.

Sweep (us per call in a CUDA graph, 1 us timer granularity; `test_ll_sweep.py`):

| path | 4 KB | 12 KB | 16 KB | 32 KB | 48 KB | 64 KB |
|---|---|---|---|---|---|---|
| raw 4x256 (default) | 10.24 | 11.26 | 11.26 | 14.34 | 16.38 | 19.46 |
| raw 8x256 / 16x128 / 32x128 | 10.2-13.3 | 11.3-14.3 | 12.3-14.3 | 14.3-17.4 | 16.4-20.5 | 19.5-24.6 |
| LL 8x128 (default) | 5.95 | 8.19 | 8.29 | 13.31 | 18.43 | 23.55 |
| LL 16x128 / 32x64 | 6.1-7.2 | 8.2-9.2 | 10.2 | 12.3-12.5 | 17.6-18.4 | 22.5 |

LL stores carry 8 data bytes per 16-byte store, so its PCIe traffic doubles; past 16 KB it no longer wins.
In the server (agent profile, 32 KB verify all-reduces) `HOSTAR_LL_MAX_BYTES=32768` was +0.02-0.09 ms/step
(`agt_ll32` vs `agt_b5`): not adopted; the cap stays 16 KB.

## Not done, with the numbers (roadmap)

- **GDN spec-verify state writes.** `_gdn_mtp_update_kernel` stores one fp32 state copy per draft position so
  vLLM can roll back to any accepted length: 1 MB per token per GDN layer per rank (16 heads x 128 x 128 x 4 B).
  That is 0.21 ms/step on general (3 tokens) and 0.45 ms/step on agent (8 tokens, 15 us per layer). A lazy scheme
  (keep the step's starting state plus the per-token k/v/decay/beta, rebuild the accepted state at the next step)
  would write 1 state per step and stay bit-identical (same fp32 ops in the same order), but it changes vLLM's
  spec-state slot protocol (GDN metadata builder, mamba cache manager, prefix-cache alignment). Not attempted
  unattended.

## Tried this round and dropped

| change | general step ms (prose/code greedy) | agent step ms | verdict |
|---|---|---|---|
| base with draft vocab (`gen_dvb`, `agt_dvb`) | 6.836 / 6.970 | 8.718 / 8.723 | |
| HC weight prefetch with no delay (`HOSTAR_PF_BLOCKS=32`, first try) | 6.848 / 6.896 | 8.657 / 8.727 | within noise; fixed by the 1.5 us delay (adopted, above) |
| copy-engine all-gather of the target logits, first try (`VLLM_CE_ALLGATHER=1`) | 6.869 / 6.991 | 8.666 / 8.742 | invalid: `pov` mounts its own `cear.py`, which had no gather, so NCCL ran in both rows (redone below, adopted) |
| MTP=3 (with the cheaper drafter) | 7.630 / 7.692, tok/s 279/353 vs 283/362 | | worse |
| LL all-reduce up to 32 KB (agent) | | 8.958 / 9.011 vs 8.940 / 8.942 | no gain |
| sorted QSA top-k ids alone (`determinism` overlay without `detalign`; why `DET=1` prefills 64K faster), ABBA `gen_srt_b`/`gen_srt`/`gen_srt2`/`gen_srt_b2` | 64K cold TTFT 6.050 / 6.053 vs 6.105 / 6.121 s (-0.9%); 16K and decode no better | | dropped: NLL 0.98846 vs 0.98589, above the 0.987 band edge, for <1% at 64K only |

The HC prefetch: with weights already in L2 the fused mix takes 8.2 instead of 9.8 us (M=3, `patches/hcfuse/probe_l2.py`),
so ~0.14 ms/step was the ceiling. The prefetch role costs the all-reduce nothing (`patches/hostll/test_prefetch.py`:
same latency at 4-64 KB while prefetching 4.3 MB, bit-exact).
