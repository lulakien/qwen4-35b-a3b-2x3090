# Overlays

Each folder is one overlay. `launch/serve.sh` mounts the files listed in its `mounts.txt` read-only over the pinned
image (`launch/image.env`) and passes its `env` file to the container. Select overlays with `OVERLAYS=a,b,c`. When two
overlays mount the same path, the later one in the list wins, so the order in the profiles matters. Most folders also
have `stock.sha256` (the image file the overlay replaces) and `stock.diff` (the change against it), plus standalone tests.

Overlays replace **whole files** of one exact image build. They will not apply to another vLLM build without a rebase.

## In the profiles (`launch/general.sh`, `agent.sh`, `long1m.sh`)

| overlay | what it does | numerics |
|---|---|---|
| `skinny86` | Triton split-K skinny GEMM for decode token counts (M <= 16), per-shape plans tuned on a 3090; `l2pf.py`: L2 preload of the next weights (`QWEN4_L2PF`, `QWEN4_L2PF_ACT`), also used by `gdn86`, `hcfuse` and `moefast` | summation order |
| `hostar_ce` | TP2 all-reduce through mapped host memory (small messages) and the DMA copy engines (prefill sizes); `VLLM_CE_ALLGATHER=1`: the eager target-logits all-gather through the copy engines too (also in `pov/cear.py`); no P2P needed | bit-exact vs NCCL |
| `hostll` | low-latency (flag-in-word) all-reduce for messages <= 16 KB; list after `hostar_ce`. `HOSTAR_DX_MAX_BYTES`: 16-128 KB messages and int8 go through 1 KB chunks that carry their own checksum and sequence tag. One-kernel argmax / top-16 for split draft logits. `HOSTAR_PF_BLOCKS=16` extra CTAs (sleeping `HOSTAR_PF_DELAY_NS=700` first) L2-prefetch the weights `hcfuse` names for the next mix | bit-exact |
| `draftw8` | int8 draft head; `QWEN4_DRAFT_VOCAB`: the drafters score only the 98,304 most frequent tokens (+ special tokens), sharded over TP (`draft_vocab.py`, order from `tools/draft_vocab.py`); `QWEN4_DRAFT_BODY_W8` int8 DFlash2 body; `QWEN4_MTP_FC_REPL` replicated MTP fc; `QWEN4_DRAFT_HOSTTK` DFlash2 top-16 in one kernel; `QWEN4_MTP_PREFILL_ROWS` MTP prefill finishes only the last token's row | draft only, target exact |
| `qsa86` | sm_86 tile configs for QSA sparse attention | <= 1 bf16 ulp |
| `w8dense` | int8 per-output-channel weights for the dense projections (GDN, QSA, HC, shared expert, MTP fc), quantized at load; needs `skinny86` | **weight change** (NLL unchanged, see REPORT.md section 7) |
| `pov` | prefill all-reduce overlap + cross-layer pipelining (`QWEN4_POV_PIPE`, `QWEN4_POV_PRE`) + attention per part for single-sequence chunks >= 1,024 tokens (`QWEN4_POV_ATTN_SPLIT`, `QWEN4_POV_ATTN_SPLIT_QSA`, `QWEN4_POV_PRE_QSA`; uses the `gdn86`/`qsa86` hooks, falls back without them; `notes/attn-split.md`) + row-sharded hyper-connections (`QWEN4_POV_HCSP`, GPU 0's share in `QWEN4_POV_HCSP_FRAC`: 0.54 fits a slower GPU 1, 0.5 = equal cards) + one-kernel MoE sum (`QWEN4_POV_MOESUM`). Decode: target lm_head in slices whose gathers overlap (`QWEN4_LMHEAD_PIPE`); list after `hostar_ce` (and `dflash2`) | summation order |
| `gdn86` | GDN decode in one launch with a per-token log instead of one full state per draft position (`QWEN4_GDN_LAZY`), qkvz + ba as one GEMV (`QWEN4_GDN_BA_FUSE`, needs `skinny86` and `w8dense`); consumes `pov`'s prefetched projections. Also replaces `mamba_utils.py` and `mamba_hybrid.py` | summation order |
| `hcfuse` | the hyper-connection mix in one launch for M <= 16; needs `w8dense`. `QWEN4_HC_PREFETCH=1` tells `hostll` which mix's weights come next | error vs fp64 identical to unfused |
| `moefast` | small-M MoE routing (top-k + Marlin alignment) in one kernel; deterministic alignment at every M; `QWEN4_MOEFAST_SUMADD` top-k sum + shared add in one kernel; `QWEN4_MARLIN_PREFILL_BSM` prefill segment size | bitwise-identical expert choice; prefill rounding |
| `dynk` | the target verifies 2, 3, 5 or 7 drafts per step, chosen on the GPU from the drafter's own confidence (agent profile, up to 4 running requests). `QWEN4_DYNK=0` = always 7; model and thresholds come from `bench/dynk_tune.py`, re-run it when step costs change | draft only, sampling unbiased; batch-shape rounding |
| `headscreen` | target lm_head: an int8 copy and a proven error bound pick the tokens that can be among the best, only those are scored from the bf16 rows (`QWEN4_HEADSCREEN`, 0 = off; +243 MiB per GPU). Greedy and top_k <= 24 (the server default is 20); a batch with any other request (logprobs, penalties, logit bias, structured output, no top_k) uses the full head. `QWEN4_HEADSCREEN_CHECK=1` also runs the full head and counts differences. List after `pov`, whose `model.py` calls it | same tokens as the full bf16 head |
| `ckpt` | prefix cache: a running chat's resume state is evicted last (`QWEN4_STATE_PIN`), superseded states first (`QWEN4_STATE_DROP_OLD`), no scratch state blocks (`QWEN4_GDN_NOSCRATCH` in `gdn86`, needs its `mamba_hybrid.py`), and resume points every `PREFIX_UNIT` tokens on the agent profile too | none |
| `inprep` | input preparation in fewer launches (`QWEN4_INPREP`) | bit-exact |
| `pleram` | n-gram table pinned at its exact size with `cuMemHostAlloc` (`QWEN4_PLE_EXACT`); torch's pinned allocator rounds up to a power of two. `patches/pleram/run_test.sh` | bit-exact |
| `dflash2` | the DFlash2 drafter's tap patch (agent profile only); list before `pov` | none |

## Optional

| overlay | what it does |
|---|---|
| `detalign`, `determinism` | appended by `DET=1`: deterministic MoE alignment and sorted QSA top-k ids, so identical requests give bit-identical outputs (batch 1) |
| `hostar` | the host-memory all-reduce alone (superseded by `hostar_ce`) |
| `tapdump` | records the DFlash2 drafter's target taps during prefill for drafter fine-tuning; list last, inert unless `QWEN4_TAP_DUMP_DIR` is set (`notes/drafter-finetune-runbook.md`) |
| `qsamr` | multi-row QSA prefill kernel. Faster on synthetic data, slightly slower end to end, so not used (`notes/qsamr.md`) |

## Debugging only

`specfield`: forced-token replay (`vllm_xargs={"trace": [...]}` with `--enable-trace-replay`) for `bench/resume_check.py`,
`preempt_check.py`, `warm_al.py` and `spec_state_check.py`. Never use it in a serving profile.

`confrec`: drafts and selector scores at every output position during replay (`scripts/job_rec.sh`). `dynkcheck`: compares the batch layout `dynk` makes on the GPU with the stock one.

`detdump`, `detprobe`, `detprobe_pov`: hooks that dump per-layer checksums to find where two runs diverge
(`notes/determinism-sm86.md`). They slow the server down and write to the cache directory.
