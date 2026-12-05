# Attention split per part in prefill (`QWEN4_POV_ATTN_SPLIT`, round 5)

Roadmap item 1 (REPORT.md section 10). Scope: the prefill path of the `pov` overlay (2-part copy-engine all-reduce
overlap with cross-layer pipelining, `notes/speed-round4.md`). Decode is untouched: the new code runs only for
chunks of >= `QWEN4_POV_MIN_TOKENS` (1024) tokens of exactly one prefill sequence; any other batch takes the old
path.

## 1. Where the time went

Fresh baseline trace (`results/profile/prefill_split_off_rank0.*`, general profile, 24K cold prefill = 3 chunks of
7,616 + 1,005 tokens, rank 0, compute stream only, `scripts/stream_idle.py`): span 2,273 ms, compute busy 1,843
ms, idle 405 ms, of which 276 + 24 ms right after an `out_proj` / `o_proj` GEMM (123 GDN + 41 QSA layer-chunks,
~2.2 ms each). The tail started both parts' attention all-reduces only after the whole attention had run, so the
compute stream had nothing to do until part 0's transfer (~1.5-2 ms for 15.7 MB) landed.

## 2. What was done

Three switches in `patches/pov/model.py` (default off in the code; all three on in `patches/pov/env`, i.e. in the
general, agent and long1m profiles, since 2026-12-05 04:31), plus hooks in `patches/gdn86` and `patches/qsa86`. Turn them off
with `EXTRA_ENV=-e,QWEN4_POV_ATTN_SPLIT=0,-e,QWEN4_POV_PRE_QSA=0` (`SPLIT_QSA` needs `SPLIT`):

**`QWEN4_POV_ATTN_SPLIT=1` - GDN layers (30 of 40).** A GDN layer's prefill attention runs per part: fused conv
(`gdn_prefill_conv`; the conv window carries over in the conv cache), FLA chunked scan with the recurrent state
handed from part to part (exactly what chunked prefill does across scheduler chunks; the first part gathers the
cached state, the last one scatters the final state), gated RMSNorm, `out_proj` written into the part's rows, then
that part's copy-engine all-reduce starts at once (`_pov_split_part`). The GDN side is
`QwenGatedDeltaNetAttention.pov_split_metadata` / `pov_attn_part` / `pov_split_init` in the gdn86 overlay.
- With `QWEN4_POV_PIPE` (profile default) the *previous* layer's tail runs part i of the next GDN layer's
  attention, `in_proj` included, right after part i's HC mix and before it waits for part i+1's MoE all-reduce
  (replaces `QWEN4_POV_PRE` for those layers). So part 0's attention also fills the wait for the previous layer's
  last MoE part, and part 0's attention all-reduce is in flight while part 1 is mixed, projected and attended.
  The next layer then skips its attention and its tail picks up the in-flight handles (`_POV_ATTN`).
- Layers that no tail feeds (layer 0, the PLE layer 1) split inside their own forward (`_pov_split_layer`).
- Part bounds move onto the 64-token FLA chunk grid (`_pov_bounds`: 7,616 -> 3,840 + 3,776), for every layer's
  tail. With aligned bounds the split scan does the same chunk work as the unsplit one: the standalone test is
  **bitwise identical** (outputs, final recurrent state, conv window, prefix-cache checkpoint).
- Prefix-cache checkpoints (block size 1,088): the part holding the checkpoint offset stores it, a checkpoint on
  the part bound is that part's final state, the exporter runs after the last part. Uses a private 1 MB buffer.
- Only one prefill sequence and nothing else in the batch (`pov_split_metadata`); the copy-engine all-reduce
  slot rule (`cear.SLOTS = 2 * splits`) still holds because every start still follows the finish of the call two
  before it, which the peer started only after finishing the call four before (checked for any split count).

**`QWEN4_POV_ATTN_SPLIT_QSA=1` - QSA layers (10 of 40), by query parts.** Projections, indexer and the whole
chunk's K/V write run as before; then the sparse attention runs per query-row range through a hook in qsa86's
`qsa_sparse_paged_attention` (`_POV_ROWS`), and after each range `o_proj` of those rows + its all-reduce start
(`_pov_qsa_forward` replicates `Qwen4ExpQSAAttention.forward` up to `_run_qsa`). Rows are independent once
selected and the sm_86 prefill table runs one split (no merge), so this is bitwise identical too. QSA layers are
not pipelined into the previous tail (that would need per-part indexer metadata).

**`QWEN4_POV_PRE_QSA=1`.** The tail computes the next QSA layer's fused qkv+indexer projection per part (the QSA
counterpart of `QWEN4_POV_PRE`), filling the wait for the previous layer's last MoE part.

Files: `patches/pov/model.py`, `patches/gdn86/qwen_gdn_linear_attn.py`, `patches/qsa86/qsa.py` (+ `stock.diff`
of each), tests `patches/gdn86/test_pov_split.py`, `patches/qsa86/test_pov_rows.py`, `scripts/stream_idle.py`,
`bench/logprob_ref.py --long`, matrices `experiments/matrices/matrix_split*.txt`.

## 3. Standalone tests

`patches/gdn86/test_pov_split.py` (calls the real `_forward_core` + gated norm vs `pov_attn_part`, TP2 per-rank
shapes, MTP-2 conv state): 7,616 / 1,024 / 4,000 / 8,192 tokens, 2 and 3 parts, with and without an initial state
(conv + recurrent), prefix-cache checkpoints inside part 0, inside part 1 and exactly on the bound: **max abs error
0, bitwise equal** for the output, final recurrent state, conv window and both checkpoint states, and the split run
is deterministic. Core time 7,616 tokens: 1,228 us unsplit, 1,252 us split (+2%). Per-part chunk metadata equals
the FLA helpers'.

`patches/qsa86/test_pov_rows.py`: 7,616 rows at 16K and 64K context, 3,808 rows, 3 parts: bitwise equal,
deterministic, callbacks in order, a plan for another row count does not fire. Split kernel time +3-6% (9.23 ->
9.82 ms at 16K, 9.79 -> 10.08 ms at 64K): each range ends in its own ragged last wave.

## 4. A/B (back-to-back boots, `scripts/matrix.sh`, frozen snapshot of the tree)

GEMM rate before the runs: 93.9 / 90.7 TFLOPS (GPU0 / GPU1, `tools/gemm_tflops.py`), gpu-unlock active.

General profile (MTP-2), three back-to-back rounds, each with its own baseline in the same matrix (`results/split_*`;
round 3 = `matrix_split_final.txt` with the final code). Step = median over 3 runs of accept length / decode tok/s
(ms per target step, c1 greedy, 512 tokens):

| label | switches | 16K cold s | 64K cold s | short cold s | prose step ms | code step ms |
|---|---|---|---|---|---|---|
| `split_base`, `_base2`, `_base3` | none | 1.571, 1.580, 1.577 | 6.505, 6.537, 6.508 | 0.217, 0.221, 0.221 | 7.215, 7.243, 7.231 | 7.290, 7.303, 7.298 |
| `split_gdn`, `_gdn2` | SPLIT | 1.507, 1.512 | 6.236, 6.238 | 0.206, 0.207 | 7.247, 7.244 | 7.304, 7.301 |
| `split_gdnqsa`, `_gdnqsa2` | + SPLIT_QSA | 1.488, 1.482 | 6.158, 6.151 | 0.207, 0.203 | 7.263, 7.259 | 7.310, 7.304 |
| `split_all`, `_all2`, `_all3` | + PRE_QSA | 1.478, 1.482, 1.479 | 6.151, 6.138, 6.145 | 0.208, 0.208, 0.203 | 7.238, 7.246, 7.227 | 7.295, 7.284, 7.312 |
| `split_all3p` | all + `QWEN4_POV_SPLITS=3` | 1.561 | 6.399 | 0.223 | 7.269 | 7.320 |

Means: **64K cold 6.517 -> 6.145 s (-5.7%)**, **16K cold 1.576 -> 1.480 s (-6.1%)**, short 0.220 -> 0.206 s; GDN
alone gives -4.3% at 64K, QSA another -1.3%, PRE_QSA ~-0.2% (noise level). Decode step unchanged: prose 7.230 ->
7.237 ms, code 7.297 -> 7.297 ms (run-to-run spread +-0.015 ms). Three parts lose to two (6.399 s at 64K): more,
smaller GEMMs and QSA waves cost more than the extra overlap brings.

Agent profile (DFlash2, `results/split_agt_base`, `results/split_agt`): 64K cold 6.278 -> 5.901 s (-6.0%), 16K
1.516 -> 1.426 s (-5.9%), short 0.226 -> 0.206 s; step 8.926 -> 8.887 ms (prose c1 greedy, noise). One round.

On the lead's 04:03 decode defaults (draft vocab, `QWEN4_HC_PREFETCH`, hostll prefetch; `matrix_split_new.txt`,
baseline in the same matrix): `split_base4` -> `split_all4` 64K cold 6.496 -> 6.131 s (-5.6%), 16K 1.569 -> 1.473 s
(-6.1%), short 0.218 -> 0.200 s; step prose 6.684 -> 6.710 ms, code 6.743 -> 6.756 ms. The small step increase did not hold up: in an ABBA
decode check with the split row first (`matrix_split_dec.txt`, `CONTEXTS=short`, `split_all5`, `split_base5`,
`split_base6`, `split_all6`) the split rows are 6.692 / 6.698 ms (prose) and 6.749 / 6.741 ms (code) against 6.705 /
6.710 and 6.757 / 6.750 ms for the baseline rows, i.e. no difference.

## 5. Gates

All on the general profile with all three switches unless noted (`results/split_*`, `results/split_quality`).

| gate | result |
|---|---|
| `DET=1` + `bench/det_check.py` (`results/split_det`, `DETCHECK=1`) | **pass**: prefill 4,219/4,219 positions bitwise over 3 runs (the 3,328-token `repo_code` prompt runs the split), decode 1,280/1,280, 5/5 sequences |
| `DET=1` repeatability on a 21,908-token prompt (3 chunks, split with carried state) | **not bit-repeatable, but neither is any config without the split** (pre-existing, see section 7). Three identical requests per boot, `rep_*.json`: split 4,715-15,565 / 21,908 positions bitwise, first difference at 3,842 (part 1 of chunk 0, bound 3,840); base 4,541-4,587, first difference at 3,809 (part 1 of chunk 0, bound 3,808). Mean abs dlogprob between runs 0.0007-0.0023 in both |
| NLL (`bench/nll.py`) | 0.9859 in every general config with and without the switches (0.9885 under `DET=1`, as in every earlier DET run); agent 0.9828 / 0.9828. Within 0.976-0.987. The NLL prompts are < 1,024 tokens, so they do not run the split - hence the long-prompt check below |
| long-prompt logprobs (`bench/logprob_ref.py --long 80000`, 21,908 tokens, ref = base config under `DET=1`) | split `DET=1`: mean abs dlogprob 0.0094, p99 0.234, top-1 agreement 99.13%, NLL 0.1761 -> 0.1759; split, final config: 0.0096 / 0.235 / 99.21% / 0.1763. A/A floor (same base config without `DET=1`, i.e. only summation order changes): 0.0091 / 0.219 / 99.16% / 0.1763. Same size as the floor: the split only moves the part bound (7,616 -> 3,840 + 3,776 rows), so some GEMMs see other M and other tiles |
| short-prompt logprobs (7 texts, 4,212 tokens, below the split threshold) | split `DET=1` vs base `DET=1`: bitwise identical (mean abs dlogprob 0.0) |
| toolcall parity | **pass** in every config (general, agent, DET) |
| needles (`bench/needle.py`, final config, `results/split_quality/needle_split.json`) | 3/3 at 16K, 64K and 128K (TTFT 1.50 / 5.89 / 12.32 s) |
| decode step unchanged | **pass**: prose c1 greedy 7.230 -> 7.237 ms, code 7.297 -> 7.297 ms (3-round means, section 4); agent 8.926 -> 8.887 / 9.035 -> 9.012 ms. ABBA check on the 04:03 defaults: no difference (section 4). Every new branch is gated on a chunk of >= 1,024 tokens |

## 6. Where the time goes now

Both ranks, 24K cold prefill, general profile, back-to-back boots (`results/profile/prefill_split_off2_rank{0,1}`
vs `prefill_split_all2_rank{0,1}`, `scripts/stream_idle.py`, `scripts/trace_summary.py`):

| | off rank 0 | off rank 1 | all rank 0 | all rank 1 |
|---|---|---|---|---|
| span ms | 2,289.6 | 2,289.5 | 2,107.2 (-8.0%) | 2,107.3 |
| compute busy ms | 1,833.7 | 1,907.2 | 1,875.9 | 1,992.1 |
| compute idle ms | 428.8 | 356.5 | 211.6 | **84.4** |
| idle right after `out_proj`/`o_proj` GEMM | 279 + 24 | 196 + 18 | 96 + 25 (at half M cuBLAS picks a cutlass kernel) | 18 |
| copy-engine streams busy ms | 769 / 740 | 780 / 741 | 664 / 629 | 734 / 634 |
| GEMM / Marlin / QSA / GDN kernel ms | 573 / 381 / 322 / 55 | 605 / 402 / 337 / 58 | 596 / 391 / 339 / 57 | 642 / 420 / 366 / 60 |

- **Rank 1 is now the critical path and its compute stream is 94.5% busy.** Its remaining 84 ms of idle are 35 ms
  of small gaps between elementwise kernels, 20 ms at the start of each forward (embedding) and 18 ms after one bf16
  256x128 GEMM type (41 launches). Rank 0 idles 212 ms, but that is waiting for rank 1's half of each all-reduce (its own send finishes
  first), not for transfers. There is little overlap left to win on this path; further prefill gains must come
  from compute on rank 1.
- GPU1 runs the same kernels ~6% slower than GPU0 (busy 1,992 vs 1,876 ms; isolated GEMM rate 90.7 vs 93.9
  TFLOPS), and the split adds compute: +42 ms on rank 0, +85 ms on rank 1. Sources: GEMMs at half M (`in_proj` /
  `out_proj` per part; +23 / +37 ms), the QSA kernel per row range ending in its own ragged last wave (+17 / +29 ms;
  the standalone test shows +3-6%), and Marlin +10 / +18 ms for unchanged work, most likely lower clocks once the
  gaps are gone (both cards are at the 280 W cap; not verified with clock traces).

## 7. What did not work / limits

- **Batch shape.** The GDN split needs exactly one prefill sequence and nothing else in the batch
  (`pov_split_metadata`); a chunk that shares its batch with decodes (another user decoding, MTP drafts) takes
  the old path. Single-user TTFT is what the profiles target, so this was left out.
- **QSA layers are not pipelined into the previous tail** (that would need the indexer and top-k per query part);
  QSA splits only after its full projection, indexer and K/V write. `QWEN4_POV_PRE_QSA` moves the projection into
  the previous tail but gains only ~0.2% (noise level); it is on because the gates were run with it.
- **Compute overhead** of the split (see section 6): ~40-85 ms per 24K prefill, i.e. the gross overlap win is
  ~10% and the net ~6-8%.
- **Part bounds on the 64-token grid** apply to every layer's tail when the switch is on (7,616 -> 3,840 +
  3,776), so MoE/HC rows per part change too; this is the only systematic numeric difference vs off (the attention
  itself is bitwise identical).
- **3 parts** (`QWEN4_POV_SPLITS=3`, `split_all3p`): 64K 6.399 s vs 6.145 s with 2 parts; the split code handles any
  part count (the standalone tests cover 3), but 2 stays the default.
- **`DET=1` is faster at 64K** (5.99 s with the split vs 6.14-6.15 s without `DET=1`; earlier `det_pre` 6.45 vs
  ~6.5 s). Not investigated; a guess is that the `determinism` overlay's sorted QSA top-k ids give the sparse
  attention better locality at long context. Worth a look as a separate item.
- **`DET=1` does not cover multi-chunk prompts (pre-existing).** `bench/det_check.py` prompts are <= 3,328
  tokens (one chunk). On the 21,908-token prompt (3 chunks) three identical requests in one boot differ in every
  config tried (`results/split_quality/rep_{base,split,povoff,nopipe}_{1,2,3}.json`, `DET=1`, prompt logprobs, so
  no prefix-cache reads). Where the first differing position lands depends on the config:

  | config | first differing position | bitwise positions |
  |---|---|---|
  | pov off (`QWEN4_PREFILL_OVERLAP=0`) | 7,628 (chunk 1, just after 7,616) | 8,241-8,288 / 21,908 |
  | pov, no pipelining (`QWEN4_POV_PIPE=0`, `QWEN4_POV_PRE=0`) | 11,424 (= 7,616 + 3,808: part 1 of chunk 1) | 11,927-12,200 |
  | pov + pipe + pre (profile default) | 3,809 (part 1 of chunk 0) | 4,541-4,587 |
  | + attention split (this work) | 3,842 / 4,761 (part 1 of chunk 0, bound 3,840) | 4,603-15,565 |

  So the split does not introduce it: it is there without pov at all, and pov's pipelining only moves it earlier.
  It looks like a timing-dependent race somewhere in the chunked prefill (it hits later chunks or parts, whatever
  ran before them on another stream), not a summation-order choice. Not chased further here; the differences are
  noise-sized (mean abs dlogprob 0.001-0.002).
- Agent profile (DFlash2) measured once (one A/B pair); general profile four A/B rounds plus the ABBA decode check;
  long1m profile (FP8 KV, 4,096-token chunks; `needle_l1m_{off,split}{,2}.json`, ABAB boots): needles 3/3 at 64K
  and 256K in all four, TTFT 64K 6.78 -> 6.42 s (-5.3%), 256K 29.66 -> 28.22 s (-4.9%); not run at 1M.
