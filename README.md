# qwen4-35b-3090

Qwen4-35B-A3B (our W4A16 build of Qwen's official weights) on 2x RTX 3090 with vLLM TP2. See REPORT.md for decisions, numbers and next steps.

| path | what |
|---|---|
| `launch/general.sh`, `launch/agent.sh`, `launch/long1m.sh` | the tuned profiles (MTP-2 / DFlash2 / 1M context) on `127.0.0.1:8020`, container `qwen4-w4a16` |
| `launch/serve.sh` | the base launcher: env knobs documented in its header; with no env it starts the stock baseline |
| `launch/image.env` | pinned image digest |
| `patches/<name>/` | opt-in overlays: `mounts.txt` (file → container path, mounted read-only; a later overlay in `OVERLAYS` replaces an earlier one's file at the same path, e.g. `pov` over `hostar_ce`/`dflash2`), `env`, `stock.diff`, `stock.sha256`, standalone tests |
| `quant/` | W4A16 builder (tonyd2wild's MIT script + provenance), size manifests |
| `bench/` | stdlib benchmark harness; `bench/README.md` |
| `scripts/` | `fullsuite.sh`, `matrix.sh`, `table.py`, profiling/micro-benchmarks, `fetch_bf16_src.sh` |
| `results/<label>/` | raw JSON/CSV per configuration; `results/*table*.md`, `results/mtp_acceptance.md`, `results/profile/*.md` |
| `notes/` | Inkling lessons, sm_86 code study, QSA and copy-engine all-reduce notes, plan |
| `meta/` | config/index/tokenizer files of the two Qwen repos at the pinned revisions |

Weights: `~/ai/models/qwen4-35b-a3b-w4a16-fp8ple` (served), `~/ai/models/qwen4-35b-a3b-fp8` (Qwen FP8 n-gram shards; hard links), `~/ai/models/qwen4-35b-a3b-dflash2` (RadixArk drafter @cb9d9b2).
GPU work is serialized with `flock /tmp/qwen4-gpu.lock` (the suite scripts take it).
