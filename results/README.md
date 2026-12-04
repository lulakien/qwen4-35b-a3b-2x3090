# Results

One folder per server configuration. Each holds the raw JSON from `bench/` (`decode_ab.json`, `agent_stream.json`,
`nll.json`, `toolcall_parity.json`, `needle.json` for full suites), the exact launch (`command.txt`, `config.env`),
the server log and a `summary.md`. Tables across folders: `python3 scripts/table.py LABEL...`; decode step time:
`python3 scripts/steptime.py LABEL...`.

## Current profiles (the README numbers)

| folder | what |
|---|---|
| `full4_general`, `full4_agent` | full suites of `launch/general.sh` and `launch/agent.sh` after round 4 (`full4_table.md`) |
| `ctx1m_general_pov` | `launch/long1m.sh`: 1M-token needle, agent stream at 1M |
| `mtp1_bf16kv_ram` | the stock baseline (no overlays, MTP=1) |

## History

| folders | what |
|---|---|
| `final_*`, `final2_*`, `final3_*` | earlier profile rounds (BF16 dense; + w8dense; + pov) with their tables |
| `stock_*`, `opt_*`, `skinny86_*`, `profA*`, `profB*` | stock options and the first optimization steps (REPORT.md section 6) |
| `general_*`, `agent_*`, `join_*` | single-option experiments: DBO, HC-SP, MNBT, pov splits, w8all, fused split-K |
| `gen_*`, `agt_*` | round-4 A/B runs (`notes/speed-round4.md` maps each label to its change) |
| `det_*`, `det_bisect`, `aa_probe` | determinism work: `DET=1` bit-exactness checks (`det_check.json`) and the bisection (`det_ab_table.md`) |
| `spec_al`, `spec_latency`, `mtp_acceptance.md` | speculative-decoding acceptance and per-step timing |
| `soak_agent` | long multi-turn agent soak |
| `profile/` | torch-profiler summaries (`*.md`); the raw traces (`*.json.gz`) are not committed |

Matrix inputs for the A/B runs are in `experiments/matrices/`.
