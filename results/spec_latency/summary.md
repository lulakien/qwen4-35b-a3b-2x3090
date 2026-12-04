# Speculative decoding: acceptance, latency split, spec-off, VRAM (final3 profiles, 2026-12-04)

Builds: `launch/general.sh` (MTP k=2) and `launch/agent.sh` (DFlash2), both with skinny86, hostar_ce, draftw8, qsa86, w8dense, pov.

## Configuration
| | general | agent |
|---|---|---|
| method | Qwen4 built-in MTP head (1 MTP layer + int8 copy of the lm_head) | RadixArk DFlash2 drafter (5 layers, block diffusion) |
| draft tokens per step | 2 (`num_speculative_tokens: 2`), drafted autoregressively, 2 drafter passes | 7; block size 8 (1 anchor + 7 mask positions), all drafted in 1 parallel pass |
| tree | none: a single chain, verified by greedy/rejection prefix match | none: a single chain |
| drafter input | target last hidden state; `index_share_for_mtp_iteration: true` reuses the QSA top-k selection across MTP passes | target hidden states tapped at layers 19, 23, 27, 31, 35 |
| tokens verified per step | 3 | 8 |

## Mean acceptance length (tokens emitted per target step, incl. the bonus token), 5 runs × 512 tokens each
| | general prose | general code | agent prose | agent code |
|---|---|---|---|---|
| greedy | 2.04 | 2.54 | 2.26 | 4.68 |
| sampled (T=0.7, top-p 0.8, top-k 20) | 1.94 | 2.49 | 2.05 | 4.35 |

## Acceptance rate per draft position (share of steps whose draft is accepted up to and including position i)
| | pos 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| general prose greedy | 0.70 | 0.34 | | | | | |
| general prose sampled | 0.66 | 0.28 | | | | | |
| general code greedy | 0.92 | 0.62 | | | | | |
| general code sampled | 0.89 | 0.60 | | | | | |
| agent prose greedy | 0.61 | 0.29 | 0.16 | 0.09 | 0.05 | 0.04 | 0.02 |
| agent prose sampled | 0.53 | 0.25 | 0.12 | 0.07 | 0.04 | 0.02 | 0.01 |
| agent code greedy | 0.83 | 0.70 | 0.60 | 0.50 | 0.42 | 0.33 | 0.29 |
| agent code sampled | 0.79 | 0.65 | 0.55 | 0.46 | 0.36 | 0.29 | 0.25 |

Source: `results/final3_{general,agent}/decode_ab.json` (`accepted_per_pos`).

## Per-step latency split, 1 stream, short context (ms, median over 63-127 steps)
GPU timeline of rank 0, torch profiler (`scripts/spec_step_split.py`; traces `results/profile/decode_{general,agent}_{prose,code}_rank0.json.gz`).
Wall time per phase; GPU-busy time is within 0.1 ms of it.

| | prep | verifier (target forward) | rejection sampling | drafter | step total |
|---|---|---|---|---|---|
| general prose (MTP-2; verifies 3 tokens) | 0.10 | 6.55 | 0.07 | 1.20 (2 passes, ~0.6 each) | 7.93 |
| general code | 0.10 | 6.54 | 0.07 | 1.19 | 7.90 |
| agent prose (DFlash2; verifies 8 tokens) | 0.10 | 8.15 | 0.07 | 1.26 (1 pass) | 9.59 |
| agent code | 0.10 | 8.19 | 0.07 | 1.24 | 9.62 |
| spec off (1 token per step) | | | | | 5.75 (= 1000/174) |

Cross-check without the profiler: 324 tok/s ÷ AL 2.54 = 7.84 ms per step (general code); 479 ÷ 4.68 = 9.77 ms (agent code).

## Speculative decoding off (`MTP=0`, same overlays; `results/general_nospec/`)
| | prose greedy | code greedy | 4-stream code aggregate | agent stream 16K |
|---|---|---|---|---|
| spec off | 174 | 173 | 522 | 169 |
| general (MTP-2) | 260 | 324 | 845 | 306 |
| agent (DFlash2) | 238 | 479 | 1,007 | 340 |

## VRAM per GPU (TP2, both GPUs within 50 MB of each other)
| | weights (vLLM "Model loading") | KV cache | CUDA graphs | peak activation | nvidia-smi, idle server | nvidia-smi peak under load |
|---|---|---|---|---|---|---|
| general | 10.98 GiB | 9.54 GiB | 0.43 GiB | 0.72 GiB | 20.7 GB | |
| agent | 11.39 GiB | 9.22 GiB | 0.64 GiB | 0.85 GiB | 20.6 GB | 22.8 / 22.3 GB (20-min soak) |
| spec off | 10.61 GiB | 10.09 GiB | 0.17 GiB | 0.94 GiB | 22.3 GB | |

`--gpu-memory-utilization 0.94` (22.16 GiB budget of 23.58 GiB). The KV pool takes whatever the weights, graphs and activations leave. The n-gram (Engram) table, Qwen's FP8 table of 20.5 GB, is not in VRAM; it sits in pinned host RAM.
