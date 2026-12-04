# Speed round 4 (2026-12-04): quality-neutral decode + prefill overlays

Scope: only changes that keep the target model's numerics (kernel summation order at most) or touch draft
proposals only (verification keeps outputs exact). Lossy items from the speed study
(`~/ai/qwen4-speedscan/SPEED_OPPORTUNITIES.md`: P1 compressed all-reduce, D9 int4 dense, D10 int8 target
lm_head) were not applied.

Method: `scripts/matrix.sh` (decode_ab, agent_stream short/16k/64k, NLL, tool parity), step time =
decode_ab `inter_chunk_ms` p50 (`scripts/steptime.py`), `DETCHECK=1` for `DET=1` bit-exactness
(`bench/det_check.py`), then `scripts/fullsuite.sh` with needles for the final profiles.

## What landed (cumulative, c1 greedy prose step ms / 64K cold TTFT)

| step | general ms | agent ms | 64K cold (general) | notes |
|---|---|---|---|---|
| start (final3 overlays) | 7.756 | 9.647 | ~6.9 s | |
| + `hostll` (LL all-reduce <= 16 KB) | 7.646 | | | bit-exact |
| + `gdn86` (Triton GDN MTP decode, <= 2 reqs) | 7.541 | 9.449 | | per-row math unchanged |
| + `hcfuse` (one-launch HC mix, M <= 16) | 7.297 | 9.242 | 6.87 s | error vs fp64 identical to unfused |
| + `pov` pipelining (`QWEN4_POV_PIPE=1`, 2 parts) | 7.32 (noise) | | 6.58 s | next layer's HC mix per part |
| + `moefast` (`QWEN4_MOEFAST_FUSE=0`) | 7.214 | 9.110 | 6.63 s | bitwise-same top-k; deterministic align |
| + replicated MTP fc (`QWEN4_MTP_FC_REPL=1`) | 7.204 | | 6.59 s | no all-gathers in MTP fc |
| + next-layer GDN in_proj in the tail (`QWEN4_POV_PRE=1`) | 7.193 | | 6.49 s | GEMMs write row slices, no cat |
| + int8 DFlash2 drafter body (`QWEN4_DRAFT_BODY_W8=1`) | | 8.944 | | draft-only; qkv_proj stays bf16 |

`DET=1` (batch-1 bit-exact): was +0.25 ms/step; with moefast and the Triton row sort in
`patches/determinism/qsa_indexer.py` (`_sort_rows_desc`, 22.4 -> 2.7 us per call, `torch.equal` to
`torch.sort`) it is 7.227 vs 7.193 ms (~free). det_check 4219/4219 prefill positions, 5/5 decodes.

NLL stayed 0.979-0.986 (band 0.976-0.987), tool parity PASS everywhere.

## Tried and dropped
- D4a local argmax in the MTP draft head (vLLM `use_local_argmax_reduction`): +0.08-0.13 ms/step.
- `VLLM_HOST_ALLGATHER_MAX_BYTES=2 MB` (target logits gather via hostag): no gain on either profile.
- `pov` with 3/4 parts under pipelining: 64K 6.61 / 6.67 s vs 6.58 s for 2 (Marlin gets fewer tokens per
  expert per part).
- moefast fused GEMM+routing kernel at M = 3..4 (its default): +0.1 ms/step on general vs FUSE=0.
- D8 (layer-2 PLE kv_proj): already at ~780 GB/s; only int8 would help (numerics change).
- Shared-expert gate fusion: runs on the aux stream under Marlin; the 0.8 ms in the kernel census is overlap.
- Phase-2 moefast (small-M W4 GEMV replacing Marlin): Marlin gate_up already 600-800 GB/s at M=3-16;
  a Triton prototype reached 137-172 GB/s (notes/moefast.md).

## Prefill: where the time still goes (pipelined trace `results/profile/prefill_pp2_rank0.*`)
24K-token cold prefill, 2,330 ms, compute stream idle 455 ms:
- 280 ms: waiting for the first part's attention all-reduce right after `out_proj` (one half-transfer per
  layer). Nothing in the layer is independent of it; closing it needs the attention core split into
  halves (GDN scan with state hand-off, QSA query halves), i.e. per-part attention metadata.
- 148 ms: waiting for the last part's MoE all-reduce (reduced further by `QWEN4_POV_PRE` on GDN layers;
  QSA layers' projections are not prefetched yet).
- QSA sparse attention 7.6 ms per QSA layer per 8K chunk (one CTA per query row): `patches/qsamr` (multi-row
  tensor-core kernel) in progress.

## Final profiles (full suites, `results/full4_*`)
general: 274/343 tok/s prose/code greedy (was 260/324), 64K cold 6.46 s (was 6.94), needles 3/3 to 250K, NLL 0.986.
agent: 249/513 (was 238/479), 64K cold 6.29 s (was 6.64), needles 3/3 at 16K/64K, NLL 0.983.

## Result folders of this round
| label | change on top of the previous row |
|---|---|
| `gen_base`, `agt_base` | start (final3 overlays) |
| `gen_la` | + LOCAL_ARGMAX (dropped) |
| `gen_ll` | + hostll |
| `gen_lg`, `agt_lg` | + gdn86 |
| `gen_lh`, `agt_lh`, `det_lh` | + hcfuse (`det_*` = same with `DET=1` and det_check) |
| `gen_pp2`/`gen_pp3`/`gen_pp4`, `det_pp2` | + pov pipelining with 2/3/4 parts |
| `gen_mf`, `agt_mf`, `det_mf` | + moefast (fused default) |
| `gen_mf0` | moefast with `QWEN4_MOEFAST_FUSE=0` |
| `gen_ag`, `agt_ag` | + host all-gather cap 2 MB (dropped) |
| `gen_fc` | + replicated MTP fc |
| `gen_pre`, `det_pre` | + next-layer GDN in_proj in the tail |
| `agt_bw` | + int8 DFlash2 body |
| `gen_qs`, `det_qs` | + qsamr (not adopted) |
| `full4_general`, `full4_agent` | final full suites |
