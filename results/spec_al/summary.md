# Acceptance on the DFlash2 model-card prompt sets (2026-12-04)

`scripts/spec_al_suite.sh` / `bench/spec_al_bench.py`. Each cell is 40 prompts per set (20 for the tap A/B), concurrency 8, max 2,048 output tokens.
AL = output tokens per verification step, pooled from the server's `/metrics` (the model card's definition). tok/s is the aggregate at concurrency 8.
Profiles: `launch/agent.sh` (DFlash2, k=7) and `launch/general.sh` (MTP, k=2), both with every overlay.

## Mean acceptance length
| profile, mode | MT-Bench | HumanEval | GSM8K | MBPP | pooled |
|---|---|---|---|---|---|
| model card (DFlash2, GB300, SGLang, NVFP4 target, thinking on, greedy) | 3.01 | 4.93 | 5.80 | 4.82 | 4.66 (6 sets) |
| agent, thinking on, greedy | 2.82 | 5.11 | 5.98 | 4.72 | 4.05 |
| agent, thinking on, T=1.0 (top-p 0.95, top-k 20) | 2.57 | 4.37 | 5.43 | 3.98 | 3.56 |
| agent, thinking off, greedy | 2.64 | 5.72 | 4.96 | 5.11 | 4.25 |
| general, thinking on, greedy | 2.11 | 2.51 | 2.62 | 2.47 | 2.37 |
| general, thinking on, T=1.0 | 2.03 | 2.43 | 2.56 | 2.35 | 2.27 |
| general, thinking off, greedy | 2.12 | 2.61 | 2.58 | 2.55 | 2.46 |
| agent, `QWEN4_DFLASH_TAP=streams_mean`, thinking on, greedy (20 prompts) | 2.04 | 3.49 | 4.12 | 3.36 | 2.70 |

The model card's T=1.0 column: MT-Bench 2.79, HumanEval 4.52, GSM8K 5.54, MBPP 4.52.

## Aggregate tok/s at concurrency 8 (thinking on, greedy)
| | MT-Bench | HumanEval | GSM8K | MBPP |
|---|---|---|---|---|
| agent (DFlash2) | 775 | 1,246 | 1,455 | 1,207 |
| general (MTP-2) | 972 | 995 | 1,052 | 1,016 |

## Findings
- **The drafter is intact on our build.** Our W4A16 target with int8 dense projections gives DFlash2 the acceptance the card reports on code and math (HumanEval 5.11 vs 4.93, GSM8K 5.98 vs 5.80). The tap patch's choice of tensor (`mix`, the HC-mixed block input) is right: `streams_mean` loses 33% of the AL.
- **The weak spot is open-ended chat/prose.** MT-Bench reaches only 2.6-2.8, and that is where DFlash2 loses to MTP-2 at concurrency 8 (775 vs 972 tok/s). Per-position acceptance there falls 0.65 → 0.41 → 0.27 → 0.18 …, so positions 4-7 rarely pay.
- **Thinking mode matters for code and math, little for chat.** Thinking off raises HumanEval and MBPP to 5.7 / 5.1 and lowers GSM8K to 4.96; MT-Bench moves little (2.64 vs 2.82).
- **Memory watchdog:** the lowest MemAvailable over the whole run was 13.1 GiB (`memwatch.csv`); one loaded server holds ~32 GB of shared memory (pinned tables), released on stop.
