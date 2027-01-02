# Results

One folder per server configuration. Each holds the raw JSON from `bench/` (`decode_ab.json`, `agent_stream.json`,
`nll.json`, `toolcall_parity.json`, `needle.json` for full suites), the exact launch (`command.txt`, `config.env`),
the server log and a `summary.md`. Tables across folders: `python3 scripts/table.py LABEL...`; decode step time:
`python3 scripts/steptime.py LABEL...`.

## Current profiles (the README numbers)

| folder | what |
|---|---|
| `final7_general`, `final7_agent` | full suites of `launch/general.sh` and `launch/agent.sh` after round 7; `r7_day_general`, `r7_day_agent`: the round-6 build on the same night (`notes/speed-round7.md`) |
| `r7_checks/` | round 7: recorded agent turns (`r7_speed_*`: b = round 6, n = round 7), draft-length tuning, screened lm_head, growing chats, resume, preemption, `DET=1`, `long1m` needle |
| `r7_conc_general`, `r7_conc_agent` | round 7: 1, 2, 4 and 8 parallel streams, and a cold 150K prompt joining a running chat |
| `r7_ple_*` | host RAM of the n-gram table: old, exact size (`pleram`) and `ENGRAM=disk`; speed, RAM log (`mem.txt`) and `DET=1` outputs (`notes/host-ram.md`) |
| `r7_ctx1m` | round 7: `launch/long1m.sh`, agent stream at 1M |
| `final6_general`, `final6_agent` | full suites of `launch/general.sh` and `launch/agent.sh` after round 6; `r6_day_general`, `r6_day_agent`: the round-5 build on the same evening (`notes/speed-round6.md`) |
| `r6_checks/` | round 6: `launch/long1m.sh` needles and NLL, four parallel growing chats (`r6_soak*`), cache capacity, mixed load, resume, preemption and long-prompt logprob checks |
| `agt_r6m*`, `gen_r6m*` | round-6 combined builds: `m1` (decode transfers, drafter, fused sum), `m3` (everything), `m3det` (`DET=1`) |
| `final5_general`, `final5_agent` | round 5: full suites of `launch/general.sh` and `launch/agent.sh` after round 5 (`final5_table.md`: vs round 4); `det6_gen`, `det6_agt`: their `DET=1` bitwise checks |
| `gen_mtp1207_*` | Qwen's 2026-12-07 MTP weight update, general profile ABBA (`old`/`old2` vs `new`/`new2`) plus `k3` (MTP=3, new weights); see REPORT.md section 1 |
| `gen_r6_*`, `agt_r6_*` | round-6 env checks: draft vocab 64K/48K, det_align off, baselines (`notes/round6-candidates.md`) |
| `ctx1m_general_pov` | `launch/long1m.sh`: 1M-token needle, agent stream at 1M |
| `mtp1_bf16kv_ram` | the stock baseline (no overlays, MTP=1) |

## History

| folders | what |
|---|---|
| `final_*`, `final2_*`, `final3_*`, `full4_*` | earlier profile rounds (BF16 dense; + w8dense; + pov; round 4) with their tables |
| `stock_*`, `opt_*`, `skinny86_*`, `profA*`, `profB*` | stock options and the first optimization steps (REPORT.md section 6) |
| `general_*`, `agent_*`, `join_*` | single-option experiments: DBO, HC-SP, MNBT, pov splits, w8all, fused split-K |
| `gen_*`, `agt_*` | round-4 and round-5 A/B runs (`notes/speed-round4.md`, `notes/speed-round5.md` map each label to its change) |
| `split_*`, `split_quality`, `needle_l1m_*` | prefill attention split A/B and quality checks (`notes/attn-split.md`) |
| `drafter_ft/` | DFlash2 drafter fine-tune rounds (`notes/drafter-finetune-runbook.md`) |
| `det_*`, `det_bisect`, `aa_probe` | determinism work: `DET=1` bit-exactness checks (`det_check.json`) and the bisection (`det_ab_table.md`) |
| `spec_al`, `spec_latency`, `mtp_acceptance.md` | speculative-decoding acceptance and per-step timing |
| `soak_agent` | long multi-turn agent soak |
| `profile/` | torch-profiler summaries (`*.md`); the raw traces (`*.json.gz`) are not committed |

Matrix inputs for the A/B runs are in `experiments/matrices/`.
