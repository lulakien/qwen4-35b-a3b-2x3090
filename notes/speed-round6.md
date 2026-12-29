# Speed round 6 (2026-12-29): lost time in decode and prefill, new agent drafter

**Summary.** Round 5 (`r6_day_*`, same-day boots of the round-5 build) -> round 6 (`final6_*`):

| | general | agent |
|---|---|---|
| decode step, prose / code greedy | 6.63 / 6.68 -> **6.29 / 6.34 ms** (-5%) | 8.57 / 8.67 -> **7.92 / 7.99 ms** (-8%) |
| 1 stream tok/s, prose / code greedy | 306 / 406 -> **322 / 431** | 253 / 533 -> **273 / 571** |
| 1 stream tok/s, prose / code sampled | 292 / 390 -> **312 / 411** | 241 / 528 -> **267 / 569** |
| 4 streams tok/s, prose / code | 736 / 967 -> **849 / 1,119** | 505 / 1,051 -> 514 / 1,035 |
| cold TTFT 16K / 64K / 131K / 262K (s) | 1.48 / 6.14 / 12.9 / 27.8 -> **1.22 / 5.10 / 10.8 / 23.5** | 1.42 / 5.93 / 12.3 / 26.4 -> **1.21 / 5.06 / 10.6 / 23.1** |
| cold prefill at 64K (tok/s) | 10,705 -> **12,899** (+20%) | 11,090 -> **12,986** (+17%) |
| KV pool (tokens) | 601,330 -> 590,324 | 553,519 -> 544,090 |

`long1m`: needles 3/3 at 250K and 999K tokens, cold TTFT 134.7 s at 999K. The agent column also changes the drafter; its tok/s moves with
acceptance from run to run, the step time does not.

Same rules as before: the target model's outputs may change only by the order of additions or roundings; anything lossy is
allowed only for draft proposals, which the target verifies. Method: one fresh trace per profile, a lost-time table per
kernel family (time now against the bandwidth, arithmetic or PCIe floor), then one change at a time with back-to-back boots.

## Where a step went (`scripts/prof_decode.sh`, `scripts/step_budget.py`)

| ms per step | general (6.60, 1,222 launches) | agent (8.60, 1,295 launches) |
|---|---|---|
| Marlin experts | 1.21 | 1.84 |
| all-reduce | 0.57 | 1.14 |
| hyper-connection mix | 0.72 | 0.68 |
| target lm_head | 0.58 | 0.58 |
| GDN state update | 0.21 | 0.43 |
| no kernel running | 0.17 | 0.14 |

Reading the weights alone (~2 GB per GPU per step) takes about 3 ms, so that is the floor for this checkpoint. The rest of the
gap is ~1,200 launches of 1-10 us each and PCIe round trips, not a few slow kernels.

## Decode changes

| change | switch | effect |
|---|---|---|
| target lm_head in vocabulary slices; each slice's gather overlaps the next slice | `QWEN4_LMHEAD_PIPE` (pov) | 0.05 ms general, 0.2 ms agent; rounding only |
| all-reduce with a checksum and sequence tag per 1 KB chunk, no flag round trip; also takes int8 (the PLE all-reduce was the last NCCL call) | `HOSTAR_DX_MAX_BYTES`, `HOSTAR_DX_MIN_BYTES` (hostll) | 0.15-0.2 ms agent (32 KB messages); bit-exact, 640,000 stress calls including injected faults |
| argmax (MTP) and top-16 (DFlash2) over the split draft vocabulary in one kernel | `LOCAL_ARGMAX=1`, `QWEN4_DRAFT_HOSTTK` | ~0.08 ms general, <= 0.05 ms agent; drafts only |
| HC weight prefetch starts after 0.7 us instead of 1.5 | `HOSTAR_PF_DELAY_NS` | 0.04-0.07 ms agent |
| MoE top-k sum + shared expert add in one kernel | `QWEN4_MOEFAST_SUMADD` | 0.05-0.07 ms agent (`agt_r6m1` vs `agt_r6m1_nosum`); bitwise equal |
| GDN conv + state update + norm in one launch, with a per-token log instead of one full state per draft position | `QWEN4_GDN_LAZY` | with the next row 0.2 ms agent, 0.1 ms general; same fp64 error as stock, summation order |
| GDN qkvz and ba projections as one GEMV | `QWEN4_GDN_BA_FUSE` | see above |
| tuned int8 plans for the four DFlash2 body shapes | `skinny86/plans_w8_sm86.json` | 1.14-1.46x per kernel, ~35 us per agent step (estimate); drafts only |

## New agent drafter

`dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (Apache-2.0) in place of RadixArk's. Accepted tokens per step on the same recorded text
(trace replay, 65,207 tokens, public vLLM sources, 95% bootstrap over sessions):

| text | RadixArk | dari | change |
|---|---|---|---|
| tool calls (JSON, edits) | 3.54 | 5.33 | +50% [+37, +70] |
| agent turns, thinking on | 2.92 | 3.30 | +13% [+10, +17] |
| agent turns, thinking off | 3.56 | 4.92 | +38% [+16, +75] |
| code prompts | 3.54 | 3.57 | +0.7% [-0.7, +2.5] |
| prose prompts | 2.12 | 2.09 | -1.5% [-2.5, -0.3] |

On 42 agent turns with thinking on, decode goes 349 -> 398 tok/s from the drafter alone. `KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2`
ties with it. `launch/agent.sh` uses dari when it is on disk and RadixArk's otherwise (`DRAFT_DIR` overrides).

## Prefill changes

| change | switch | note |
|---|---|---|
| each GPU mixes the hyper-connections for its own token rows only (reduce-scatter, mix, all-gather; same PCIe bytes) | `QWEN4_POV_HCSP`, `QWEN4_POV_HCSP_FRAC` | both GPUs used to compute the same 84 mixes. FRAC is GPU 0's share: 0.54 fits a box whose GPU 1 is ~6% slower, use 0.5 for equal cards |
| routed sum + shared gate + add in one fp32 kernel | `QWEN4_POV_MOESUM` | rounding |
| Marlin segments of 48 rows instead of 64 | `QWEN4_MARLIN_PREFILL_BSM` | less padding |
| MTP drafter prefill computes its last layers for the last token only | `QWEN4_MTP_PREFILL_ROWS` | drafts only, general profile |

## Checks

- Long prompts (21,908 tokens): mean |dlogprob| to the reference 0.0100 agent, 0.0102 general; round 5 reads 0.0097-0.0098.
- Four long prompts at once with streams decoding (`bench/mixed_load.py`): per-prompt differences 0.0064-0.0096, round 5 0.0066-0.0091.
- Resume from cached state (`bench/resume_check.py`): 0.084 right after a boundary crossed in decode, round 5 0.090; a wrong state reads ~0.59.
- Forced preemption (`bench/preempt_check.py`, 5 preemptions in 6 requests): 0.0044 with the lazy GDN state, 0.0041 without.
- `patches/pov/test_{lmpipe,cesp,ceag,hcsp_ops}.py`, `patches/hostll/test_{dx,am}.py`, `patches/gdn86/test_{gdn_lazy,lazy_protocol}.py`, `patches/moefast/test_sumadd.py`.
- Merge hazard: in `pov/cear.py` every `begin()` must be paired with `_credit()`, or the ranks deadlock when transfers mix.
- Not covered: on the agent profile a resume always lands one block earlier, so a server never resumed from a boundary crossed in decode there; only the protocol test does.
- `DET=1`, both profiles (`gen_r6m3det`, `agt_r6m3det`): 4,219/4,219 prompt positions and 1,280/1,280 decoded tokens bitwise equal over repeated runs.
- NLL 0.9859 general, 0.9828 agent (unchanged), tool parity PASS, needles 3/3 at 16K-250K on both profiles.

## Known limit: several long chats at once (agent profile)

Four chats growing from 60K to 120K tokens (`bench/soak.py --sessions 4 --minutes 4`) start evicting each other once they add up to about
440K tokens, although the pool reports ~550K; a chat that lost its cache is then read again from the start. Both builds do this and the result
varies a lot from run to run: 193 / 128 / 187 turns in 4 minutes on the round-5 build, 104 / 193 / 161 on round 6 (another round-6 boot: 119).
From 90K tokens (3 runs of 2 minutes each): 46 / 48 / 49 turns with 5-6 lost caches against 49 / 43 / 46 with 6-7. A small loss from the 2% smaller
pool cannot be ruled out. One chat at a time, both builds keep 4 x 135K tokens cached (`bench/cache_capacity.py`), so the cause is in
how concurrent requests share the pool. Not chased yet. Keeping the chats under ~400K tokens in total avoids it.


## Tried and dropped

- One launch for all-reduce + norm + HC mix: 0.05 ms on general, nothing certain on agent. It changes where a rounding happens and needs
  161 CTAs resident at once (hangs on a GPU with fewer SMs).
- The whole MoE block in one launch: slower at 8 tokens, and it may hang.
- `combine_norm` folded into the HC mix: bit-exact, 1.3-1.9 us slower per mix.
- n-gram lookup drafts: about -3% on agent turns with the new drafter (estimated from recorded text).
- `--prefix-match-unit 64`: warm turns 149 -> 97 ms for one session, but four parallel ~100K sessions took 132 s instead of 46 (9 of 12 warm
  turns missed the cache). Cause unknown; do not enable.
- 48K draft vocabulary: step -1.8%, but acceptance falls 1% (general) and 4% (agent, code).
- "cutlass" in kernel names: slower (`notes/round6-candidates.md`).

## Left

- Real PCIe peer-to-peer: the largest item, needs a patched NVIDIA driver.
- Variable draft length (k = 4 or 7 by load): +4.2% at 4 streams in one test, no quality runs yet.
- Small eager ops before the target forward: ~0.13 ms per step, hard to overlap.
- QSA score + top-k + memset in one kernel: ~0.03 ms.
