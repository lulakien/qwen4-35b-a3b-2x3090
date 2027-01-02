# Qwen4-35B-A3B on 2x RTX 3090: a vLLM recipe for consumer Ampere GPUs

Serve [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on **two RTX 3090s** with vLLM tensor
parallelism: 262K context (1M with an FP8 KV cache), PCIe only, no NVLink, no P2P, power-capped at 280 W.

Qwen's official checkpoints do not fit two 24 GB cards (BF16 needs ~73 GB on the GPUs, and sm_86 has no FP8 tensor
cores), so this recipe serves a **W4A16 build made from Qwen's own BF16 weights**: INT4 routed experts, everything
else unchanged (see [what precision you are running](#what-precision-you-are-running)). The pinned vLLM image runs
the model on sm_86 as is. This repo adds file overlays (mounted read-only over that image, nothing rebuilt) that make
it fast there, plus the launchers, the benchmark harness behind every number below, and the raw results.
**No model weights are included**; [`quant/`](quant/) rebuilds the checkpoint.

## What precision you are running

| part | in Qwen's checkpoint | how this recipe serves it |
|---|---|---|
| routed MoE experts | BF16 | **INT4, group 32, symmetric** (RTN with a per-group MSE clip search, quantized here from the BF16 shards; mean relative RMSE 0.090). W4A16 Marlin kernels, fp32 accumulation |
| n-gram embedding table (PLE/Engram, 20.5B params) | FP8 in Qwen's FP8 repo | Qwen's FP8 table byte for byte, in pinned host RAM |
| dense projections (GDN, QSA, hyper-connections, shared expert, MTP fc) | BF16 | **int8 per output channel by default** (`w8dense`, converted at load). Leave `w8dense` out of `OVERLAYS` for BF16 |
| draft heads (MTP / DFlash2 lm_head copy, DFlash2 body) | BF16 | int8 per channel. Draft proposals only; the target verifies every token |
| target lm_head | BF16 | BF16. For most requests an int8 copy first rules out tokens that provably cannot be among the best; the rest are scored from the BF16 rows, so the chosen tokens are the same (`headscreen`) |
| norms, embedding, everything else | BF16 | BF16 |
| KV cache | | BF16; FP8 E4M3 only on the `long1m` profile |

Quality checks, same harness for every row ([REPORT.md section 7](REPORT.md#7-correctness)):
- NLL on 6 fixed texts (885 tokens) is **0.978** as served, against 0.984-0.988 for the stock baseline and
  0.979 published for the FP8 reference recipe.
- int8 dense weights vs BF16: mean |Δlogprob| 0.030 against a 0.026 A/A floor, top-1 agreement 98.2% vs 98.6%.
- Planted needles are found 3/3 at 16K, 64K, 128K and 250K, and at 998K on `long1m`. Tool-call streaming and
  non-streaming outputs match.

That is a regression gate, not a full evaluation: coding and long-reasoning quality have not been compared with an
H100 deployment of the official weights.

## Results

| | stock baseline (MTP=1) | **`launch/general.sh`** | **`launch/agent.sh`** |
|---|---|---|---|
| decode, 1 stream, prose / code (greedy, tok/s) | 180 / 203 | **355 / 460** (+97% / +127%) | 328 / **622** (+82% / +206%) |
| decode, 1 stream, prose / code (sampled) | 178 / 201 | 313 / 423 | 293 / 567 |
| 4 streams aggregate, prose / code (tok/s) | 536 / 617 | 887 / 1,190 | 785 / **1,271** |
| agent stream decode at 16K / 64K / 131K / 262K | 199 / 199 / 196 / 191 | 437 / 455 / 428 / 441 | 566 / 538 / 373 / 398 |
| cold TTFT 16K / 64K / 131K / 262K (s) | 2.19 / 9.03 / 18.5 / 38.9 | 1.22 / 5.04 / 10.7 / 23.4 | **1.20 / 4.99 / 10.5 / 22.9** |
| cold prefill at 64K (tok/s) | 7,278 | 13,044 | 13,166 |
| warm agent-turn TTFT at 16K / 64K (s, prefix hit) | 0.071 / 0.119 | 0.112 / 0.134 | 0.079 / 0.083 |
| KV pool (tokens) at 262K max-model-len | 651,295 | 608,917 | 606,076 |

- **general**: MTP k=2 speculative decoding. Best for mixed chat, prose and tool use.
  Uses Qwen's 2026-12-07 MTP weights ([update steps](REPORT.md#updating-the-mtp-weights-2026-12-07)); with the older ones
  code is ~7% slower.
- **agent**: a DFlash2 drafter instead of MTP, by default
  [dari-ai's agent-tuned one](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent): on tool calls 5.3 accepted tokens per step
  against 3.5 with [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). It drafts 7 tokens, and the target
  verifies 2, 3, 5 or 7 of them per step, depending on the drafter's confidence. 3.1x the stock speed on code; prose is ~10%
  slower than general. Recorded coding-agent turns run at 400 tok/s with one chat and 196 tok/s per chat with four, waits included.
  Single-stream numbers move by up to ±25% from run to run with the accepted length.
- **long1m**: the general overlays with an FP8 KV cache, 1,048,576 max-model-len and a 1.37M-token KV pool.
  Needles 3/3 at 998K; cold 1M prompt 134 s (7,449 tok/s), warm agent turn at 1M 0.72 s, decode at 1M depth 282 tok/s
  (one run; [`results/r7_ctx1m`](results/r7_ctx1m)).
- Up to 8 concurrent streams (8 streams writing code: 1,502 tok/s total on general, 1,267 on agent;
  [`r7_conc_general`](results/r7_conc_general), [`r7_conc_agent`](results/r7_conc_agent)). For several interactive agents sharing the
  server, `MNBT=2048` keeps one agent's long prompt from stalling the others (REPORT.md section 7b).
- Batch-1 bit-exact outputs are available with `DET=1` at ~no cost (identical requests give identical tokens and
  logprobs; see Limitations).

Raw data: [`results/final7_general`](results/final7_general), [`results/final7_agent`](results/final7_agent),
[`results/r7_ctx1m`](results/r7_ctx1m); index in [`results/README.md`](results/README.md).

## Quick start

Requirements: 2x 24 GB NVIDIA Ampere GPUs (tested: RTX 3090), **64 GB host RAM** (a server takes up to ~28 GiB,
most of it the n-gram table; ~9 GiB with `ENGRAM=disk`, which should suit 32 GB machines but is not tested on one), Docker with the NVIDIA Container Toolkit, ~50 GB of disk for the checkpoints (plus room for one BF16 expert shard at a time while building).

1. Build the W4A16 checkpoint (needs the BF16 expert shards once; they are streamed and deleted as they are
   quantized, ~2.3 h on a 10 MB/s link). The commands are in [REPORT.md section 1](REPORT.md#1-checkpoint-decision).
   If downloads hang at 0-byte `.incomplete` files, set `HF_HUB_DISABLE_XET=1` (`scripts/fetch_bf16_src.sh` does).
   Built before 2026-12-07? Qwen updated the MTP weights; see
   [Updating the MTP weights](REPORT.md#updating-the-mtp-weights-2026-12-07) (3 shards, ~10 GB).
2. For the agent profile, download the drafter:
   ```bash
   hf download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --revision 3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9 --local-dir ~/ai/models/qwen4-35b-a3b-dflash2-dari
   ```
   Without it `launch/agent.sh` falls back to RadixArk's drafter at `~/ai/models/qwen4-35b-a3b-dflash2`.
3. Start a profile (pulls the pinned image on first use):
   ```bash
   launch/general.sh        # or launch/agent.sh, launch/long1m.sh
   docker logs -f qwen4-w4a16    # ready in ~60-90 s
   ```
   The OpenAI-compatible API is on `http://127.0.0.1:8020/v1`, model name `qwen4-35b-a3b-w4a16`, with the qwen4 tool
   and reasoning parsers. Stop with `launch/stop.sh`. Paths and ports are switches in the `launch/serve.sh` header
   (`MODEL_DIR`, `DRAFT_DIR`, `PORT`, `GPUS`, `MAXLEN`, ...).

### Rootless podman

Reported working on Fedora 44 with podman 5.8 ([#1](https://github.com/lulakien/qwen4-35b-a3b-2x3090/issues/1)).
Take the command from `DRY_RUN=1 launch/general.sh` and change three things: `--gpus ...` becomes
`--device nvidia.com/gpu=0 --device nvidia.com/gpu=1` (CDI), drop `--shm-size` (podman rejects it next to
`--ipc=host`), and add `--security-opt label=disable` on SELinux hosts. The overlays, the host all-reduce and the
copy-engine paths work unchanged.

## Reproduce the numbers

```bash
scripts/fullsuite.sh mylabel "MTP=2 LOCAL_ARGMAX=1 MNBT=8192 PREFIX_UNIT=64 OVERLAYS=skinny86,hostar_ce,hostll,draftw8,qsa86,w8dense,pov,headscreen,gdn86,hcfuse,moefast,inprep,pleram,ckpt"
python3 scripts/table.py final7_general mylabel
```

`fullsuite.sh` boots the configuration, runs [`bench/run_suite.sh`](bench/README.md) (decode at 1 and 4 streams,
agent streams up to 262K, needles, NLL, tool-call parity, greedy comparison, 1 Hz telemetry) and stops. For quicker
A/B runs use `scripts/matrix.sh` with a matrix file like the ones in `experiments/matrices/`, and
`scripts/steptime.py` for the decode step time.

Check the GEMM rate first (`tools/gemm_tflops.py`, see [gpu-unlock](#gpu-unlock)); prefill numbers depend on it.

## What is in the recipe

Each overlay is a folder under [`patches/`](patches/README.md), selected with `OVERLAYS=` and switched by its `env`
file. In the profiles:

| overlay | what it does |
|---|---|
| `skinny86` | Triton split-K GEMM for decode token counts, plans tuned on a 3090 |
| `hostar_ce` + `hostll` | all-reduce without P2P: mapped host memory for small messages (a flag-in-word low-latency path up to 16 KB, whose spare CTAs also L2-prefetch the next HC mix's weights) and the DMA copy engines for prefill sizes and the target-logits gather; bit-exact vs NCCL |
| `pov` | prefill all-reduce overlap and cross-layer pipelining: each half's transfer hides behind the other half's attention, MoE and the next layer's input work; each GPU mixes the hyper-connections for its own token rows only. When a request needs the full target lm_head, it runs in slices whose gathers overlap |
| `headscreen` | the target lm_head reads an int8 copy first and only the possible winners from the BF16 rows; same tokens, needs 243 MiB per GPU (not in `long1m`) |
| `w8dense` | int8 per-channel dense projections (the one weight change besides the INT4 experts) |
| `hcfuse` | the hyper-connection mix in one kernel for decode |
| `moefast` | MoE routing (top-k + alignment) in one kernel, deterministic; expert sum + shared-expert add in one kernel |
| `gdn86` | GDN decode in one launch, without writing a full state per draft token |
| `qsa86` | sm_86 tiles for QSA sparse attention |
| `draftw8` | int8 draft heads over the 98K most frequent tokens, int8 drafter body, replicated MTP projections |
| `inprep` | the small input-preparation steps before each decode step in fewer launches |
| `pleram` | pins the n-gram table at its exact size. PyTorch rounds pinned memory up to a power of two, which took 2x 16 GiB for 2x 9.5 GiB; saves ~14 GiB of host RAM, same speed and output |
| `ckpt` | prefix cache: a running chat keeps its resume state, and follow-up turns resume at 64-token steps (`PREFIX_UNIT`; not in `long1m`) |
| `dflash2` | DFlash2 drafter support (agent profile) |
| `dynk` | picks how many drafts to verify in each step (agent profile) |

How each was measured, and what was tried and rejected, is in [REPORT.md](REPORT.md) (sections 6 and 8) and
[`notes/`](notes/).

## Roadmap / help wanted

See [CONTRIBUTING.md](CONTRIBUTING.md) to help.

| # | item | expected effect | status |
|---|---|---|---|
| 1 | a draft length per request instead of one per batch | +10% or more at 4 streams (simulated) | open, needs variable-length kernels |
| 2 | fine-tune the DFlash2 drafter on this target's own outputs: the pipeline works end to end (`notes/drafter-finetune-runbook.md`), but round 1 (2.5M positions, hard-label CE, from RadixArk's drafter) moved acceptance only within noise. Next: logit-matching loss, several times more data | prose acceptance 2.1 → ≥2.5 | round 1: no gain |
| 3 | real PCIe peer-to-peer between the cards (needs a patched NVIDIA driver) | most of the remaining all-reduce time | not planned here |
| 4 | calibrated expert quantization (GPTQ/AutoRound) instead of RTN | quality | open |
| 5 | numbers on other cards (3090 Ti, A5000, A6000, 4090), NVLink pairs, stock cards without gpu-unlock | coverage | **help wanted**: open a benchmark report |

### Done so far

- **Round 7** (2027-01-02): recorded agent turns +17% with one chat and +29% with four, and several long chats keep their
  cache ([notes](notes/speed-round7.md)).
- **Round 6** (2026-12-29): decode step -5% general and -8% agent, cold prefill +17-20%, an agent-tuned drafter
  ([notes](notes/speed-round6.md)).
- **Round 5** (2026-12-05): prefill attention split per part (-5.7% cold TTFT), trimmed draft vocabulary, decode step -7% general
  and -4% agent ([notes](notes/speed-round5.md), [attention split](notes/attn-split.md)).

## Test machine

| | |
|---|---|
| GPUs | 2x NVIDIA GeForce RTX 3090 24 GB, power limit 280 W each (stock 350 W) |
| GPU links | PCIe 4.0 x8 / x8, no NVLink, no P2P (`nvidia-smi topo`: PHB) |
| GPU firmware mod | [gpu-unlock](https://github.com/Zagitta/gpu-unlock) active on both cards (see below) |
| CPU / RAM | AMD Ryzen 7 9700X, 64 GB DDR5 (59 GB usable) |
| OS | CachyOS, Linux 7.4.0-6-cachyos, NVIDIA driver 620.85.02 |
| container | Docker 29.10.2, NVIDIA Container Toolkit |
| image | `vllm/vllm-openai` @ `sha256:63a160da...` (vLLM 0.1.dev26393+gf247de72b, torch 2.14.0+cu132, triton 3.8.0, Python 3.14), pinned in `launch/image.env` |
| model | `Qwen/Qwen4-35B-A3B` @ `849378c` (BF16 experts), MTP weights from @ `c93e56b` (2026-12-07), and `Qwen/Qwen4-35B-A3B-FP8` @ `4d35041` (n-gram table), Apache-2.0 |

### gpu-unlock

GeForce Ampere cards run BF16 tensor-core math with FP32 accumulation at half rate. Zagitta's
[gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module lifts that limit. Prefill uses exactly that math
(Marlin W4A16 experts, dense GEMMs, attention), so **the prefill numbers above depend on it**; decode is
memory-bound and does not change. With the unlock these cards sustain ~92 TFLOPS dense BF16 at 280 W; a stock 3090
is rated for 71. It is third-party software that reprograms the GPU: read its README first. Check the rate with
`tools/gemm_tflops.py` before benchmarking; a GPU reset after boot silently drops the unlock.

## Limitations and known issues

- **Tied to one image build.** Every overlay replaces a whole file of the pinned build (vLLM `gf247de72b`). Pull by
  digest; a newer image will need the overlays rebased. Each overlay's `stock.diff` shows its change.
- **Tested only on RTX 3090 (sm_86).** Other 24 GB Ampere cards should behave the same but are untested.
- **Needs ~28 GiB of host RAM per server** (peak including swap, agent profile), 19 GiB of it the n-gram table. `ENGRAM=disk launch/agent.sh` reads the
  table from the SSD instead: 8.6 GiB, and recorded agent turns run 5% slower with one chat and 9% with four. Run
  one server at a time; `launch/serve.sh` refuses to start a second one or start with too little free memory
  (a second server on this 59 GB machine once took it down, before `pleram`).
- **The expert quantization is RTN, not calibrated.** NLL matches Qwen's FP8 reference within noise, but this is not
  an official Qwen quant.
- **Prefill is mostly compute-bound.** The all-reduces (~15 GB/s per direction at x8/x8) run behind compute, and each GPU is
  busy ~90% of the time, so a lower power cap slows prefill.
- **NVLink is not used.** `launch/serve.sh` sets `NCCL_P2P_DISABLE=1` and the all-reduces go through pinned host
  memory, so an NVLink pair runs the same path as PCIe (a user's NVLink pair at 250 W matched the round-4 agent
  numbers). An NVLink all-reduce could shave part of the 0.6-0.9 ms per decode step the all-reduces take; not built.
- **Temperature 0 is not bit-deterministic by default**: MoE route placement and the QSA top-k order vary between
  runs. `DET=1` makes identical batch-1 requests bit-identical (prompt logprobs and greedy decode) at ~no cost; it
  does not cover different batch mixes or prefix-cache hits, and prompts longer than one prefill chunk (8192 tokens)
  still differ at noise level (mean |Δ logprob| ~0.001-0.002) between identical requests.
- **Very long chats still compete for the cache.** Four chats growing to 120-135K tokens each keep their cache in our tests; four
  at 120-160K do not fit (simulated), and a chat that loses its cache is read again from the start.
- **New short prompts start later than in round 6**: ~10 ms on `general`, and 20-60 ms on `agent` when four arrive at once. On `general` this
  comes from the finer resume points; `PREFIX_UNIT= launch/general.sh` turns them off.
- **The draft-length tuning belongs to dari-ai's drafter.** With another one the output stays correct
  but the speed may not be the best: `EXTRA_ENV=-e,QWEN4_DYNK=0` always verifies 7, and `bench/dynk_tune.py` re-tunes it.
- **DFlash2 (`agent`) trades prose for code**: prose is ~10% slower than `general`, with one stream and with four.
- **Vision is off** (`TEXT_ONLY=1`, `--language-model-only`). `TEXT_ONLY=0` loads the vision tower; it is untested here.
- **The first boot compiles kernels** (~1-2 min); they are cached in `~/.cache/qwen4-w4a16` (`CACHE_DIR`). Delete
  the Triton cache after changing a kernel.

## Layout

```
launch/      serve.sh (all switches in its header), general.sh, agent.sh, long1m.sh, stop.sh, image.env (pinned digest)
patches/     the overlays (README.md lists them); each has mounts.txt, env, stock.sha256, stock.diff and tests
quant/       the W4A16 builder (tonyd2wild's MIT script + provenance) and size manifests
bench/       stdlib benchmark harness (README.md lists the scripts)
scripts/     fullsuite.sh, matrix.sh, table.py, steptime.py, profiling and micro-benchmarks, fetch_bf16_src.sh
tools/       env_report.sh (for issues), gemm_tflops.py (gpu-unlock check), draft_vocab.py, drafter/ (fine-tuning)
results/     raw JSON per configuration (README.md is the index); profile/ has trace summaries
experiments/ matrices/: the A/B matrix files behind REPORT.md
notes/       engineering notes: speed rounds 4-7, sm_86 code study, QSA, attention split, copy-engine all-reduce,
             determinism, hcfuse, moefast, qsamr, drafter training
meta/        config, index and tokenizer files of the two Qwen repos at the pinned revisions
REPORT.md    the long write-up: decisions, every measurement, dead ends, next steps
```

## Contributing

Benchmark reports from other cards, bug reports, ideas and patches are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md)
and the issue templates.

## License

Apache-2.0 ([`LICENSE`](LICENSE)), except:
- `quant/quantize_w4a16.py`: MIT, copied from [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) (`quant/LICENSE`).
- Overlay files under `patches/` that replace vLLM source files are modified copies of vLLM (Apache-2.0, copyright
  contributors to the vLLM project); each overlay's `stock.diff` shows the changes against the pinned image, and
  `patches/dflash2` applies tonyd2wild's Apache-2.0 tap diff.
- `meta/` holds config and tokenizer files from Qwen's model repos (Apache-2.0).

Model weights are not included.
