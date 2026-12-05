# Overlays

Each folder is one overlay. `launch/serve.sh` mounts the files listed in its `mounts.txt` read-only over the pinned
image (`launch/image.env`) and passes its `env` file to the container. Select overlays with `OVERLAYS=a,b,c`. When two
overlays mount the same path, the later one in the list wins, so the order in the profiles matters. Most folders also
have `stock.sha256` (the image file the overlay replaces) and `stock.diff` (the change against it), plus standalone tests.

Overlays replace **whole files** of one exact image build. They will not apply to another vLLM build without a rebase.

## In the profiles (`launch/general.sh`, `agent.sh`, `long1m.sh`)

| overlay | what it does | numerics |
|---|---|---|
| `skinny86` | Triton split-K skinny GEMM for decode token counts (M <= 16), per-shape plans tuned on a 3090 | summation order |
| `hostar_ce` | TP2 all-reduce through mapped host memory (small messages) and the DMA copy engines (prefill sizes); `VLLM_CE_ALLGATHER=1`: the eager target-logits all-gather through the copy engines too (also in `pov/cear.py`); no P2P needed | bit-exact vs NCCL |
| `hostll` | low-latency (flag-in-word) all-reduce for messages <= 16 KB; list after `hostar_ce`. `HOSTAR_PF_BLOCKS=16` extra CTAs (sleeping `HOSTAR_PF_DELAY_NS=1500` first) L2-prefetch the weights `hcfuse` names for the next mix | bit-exact |
| `draftw8` | int8 draft head; `QWEN4_DRAFT_VOCAB`: the drafters score only the 98,304 most frequent tokens (+ special tokens), sharded over TP (`draft_vocab.py`, order from `tools/draft_vocab.py`); `QWEN4_DRAFT_BODY_W8` int8 DFlash2 body; `QWEN4_MTP_FC_REPL` replicated MTP fc | draft only, target exact |
| `qsa86` | sm_86 tile configs for QSA sparse attention | <= 1 bf16 ulp |
| `w8dense` | int8 per-output-channel weights for the dense projections (GDN, QSA, HC, shared expert, MTP fc), quantized at load; needs `skinny86` | **weight change** (NLL unchanged, see REPORT.md section 7) |
| `pov` | prefill all-reduce overlap + cross-layer pipelining (`QWEN4_POV_PIPE`, `QWEN4_POV_PRE`) + attention per part for single-sequence chunks >= 1,024 tokens (`QWEN4_POV_ATTN_SPLIT`, `QWEN4_POV_ATTN_SPLIT_QSA`, `QWEN4_POV_PRE_QSA`; uses the `gdn86`/`qsa86` hooks, falls back without them; `notes/attn-split.md`); list after `hostar_ce` (and `dflash2`) | summation order |
| `gdn86` | GDN MTP decode through Triton V-tiled kernels for 1-2 requests; consumes `pov`'s prefetched projections | same per-row math |
| `hcfuse` | the hyper-connection mix in one launch for M <= 16; needs `w8dense`. `QWEN4_HC_PREFETCH=1` tells `hostll` which mix's weights come next | error vs fp64 identical to unfused |
| `moefast` | small-M MoE routing (top-k + Marlin alignment) in one kernel; deterministic alignment at every M | bitwise-identical expert choice |
| `dflash2` | the DFlash2 drafter's tap patch (agent profile only); list before `pov` | none |

## Optional

| overlay | what it does |
|---|---|
| `detalign`, `determinism` | appended by `DET=1`: deterministic MoE alignment and sorted QSA top-k ids, so identical requests give bit-identical outputs (batch 1) |
| `hostar` | the host-memory all-reduce alone (superseded by `hostar_ce`) |
| `tapdump` | records the DFlash2 drafter's target taps during prefill for drafter fine-tuning; list last, inert unless `QWEN4_TAP_DUMP_DIR` is set (`notes/drafter-finetune-runbook.md`) |
| `qsamr` | multi-row QSA prefill kernel. Faster on synthetic data, slightly slower end to end, so not used (`notes/qsamr.md`) |

## Debugging only

`detdump`, `detprobe`, `detprobe_pov`: hooks that dump per-layer checksums to find where two runs diverge
(`notes/determinism-sm86.md`). They slow the server down and write to the cache directory.
