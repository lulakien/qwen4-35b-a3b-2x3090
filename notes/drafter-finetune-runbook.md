# DFlash2 drafter fine-tune: runbook (prepared 2026-12-05, CPU only; nothing here has run on a GPU yet)

Plan and background: `notes/drafter-training.md`, option (a): fine-tune RadixArk's DFlash2 drafter on responses
and target taps from OUR W4A16 target. Target metric: prose AL on the agent profile 2.2-2.3 -> >=2.5 after round 1
(break-even vs MTP-2), without losing code AL (~4.6-4.7). Everything below is ready to run; section 6 lists what
only a GPU can verify, section 5 the first 15 minutes of GPU time that de-risk the rest.

## 0. What is where

| piece | path |
|---|---|
| prompt pool (24,000 train + 508 held-out eval) | `~/ai/data/drafter/prompts/{train,eval}.jsonl`, `prompts_meta.json`; built by `tools/drafter/prep_prompts.py` |
| generation (OpenAI API, resumable) | `tools/drafter/gen_data.py` |
| tap-dump overlay | `patches/tapdump/` (`model.py` = `patches/pov/model.py` + `tapdump.diff`, `tapdump.py`, `apply.sh`) |
| dump server launcher | `tools/drafter/serve_tapdump.sh` (agent profile + tapdump, dump dir mounted rw) |
| dump client | `tools/drafter/dump_taps.py` |
| dataset builder (dumps -> SpecForge offline files) | `tools/drafter/build_dataset.py` |
| checkpoint converter (vLLM/SGLang serving format <-> SpecForge canonical) | `tools/drafter/convert_dflash2.py` |
| trainer | SpecForge @`4d1f47f7` in `~/ai/drafter-env/SpecForge`, venv `~/ai/drafter-env/.venv` (torch 2.14.1+cu130, transformers 5.19.0); `~/ai/drafter-env/install.sh` rebuilds it |
| converted starting checkpoint | `~/ai/data/drafter/ckpt/qwen4-dflash2-canonical` (SpecForge canonical; round-trips byte-identically) |
| fine-tune config | `tools/drafter/configs/qwen4-w4a16-dflash2-ft.yaml` |
| held-out AL per domain | `tools/drafter/eval_al.py` |
| whole round, one command | `tools/drafter/round.sh` (holds `/tmp/qwen4-gpu.lock`, memory watchdog like `scripts/spec_al_suite.sh`) |
| CPU tests | `tools/drafter/tests/{test_pipeline_cpu,test_equivalence_cpu,smoke_train_cpu}.py` |

Data sources and licences (local use only; nothing is redistributed): UltraChat 200k shard 0 (MIT), CodeFeedback-
Filtered-Instruction (Apache-2.0), Team-ACE/ToolACE (Apache-2.0), NousResearch/hermes-function-calling-v1
(Apache-2.0); the last two were downloaded tonight to `~/ai/data/drafter/raw/` (73 MB).

## 1. One round, by hand (exact commands, in order)

All GPU steps assume you hold the GPU lock (`exec 9>/tmp/qwen4-gpu.lock; flock 9` in your shell, or use
`tools/drafter/round.sh`, which does all of this). `PY=~/ai/drafter-env/.venv/bin/python`,
`SF=~/ai/drafter-env/.venv/bin/specforge`, `D=~/ai/data/drafter`, working directory `~/ai/qwen4-35b-3090`.

```bash
# 1. server: agent profile (SPEC=dflash2, same overlays = same target build the drafter serves with) + tapdump.
#    Inert until dump_taps.py creates $D/tapdump/ARMED. Rebuilds patches/tapdump/model.py if pov changed.
FORCE=1 tools/drafter/serve_tapdump.sh
until curl -sf localhost:8020/v1/models >/dev/null; do sleep 5; done

# 2. generate (greedy, thinking per prompt record = 50/50, max 6144 new tokens, 8 streams). The budget counts
#    prompt+completion tokens = positions to dump; round N adds --skip-from $D/gen/round<k>.jsonl for k < N.
python3 tools/drafter/gen_data.py --prompts $D/prompts/train.jsonl --out $D/gen/round1.jsonl \
    --concurrency 8 --token-budget 2500000
python3 tools/drafter/gen_data.py --prompts $D/prompts/eval.jsonl --out $D/gen/eval.jsonl --concurrency 8 --limit 96

# 3. dump taps (prefill-only, unique cache_salt, max_tokens 1); then free the GPUs
$PY tools/drafter/dump_taps.py --gen $D/gen/round1.jsonl --out $D/taps/round1/train --max-len 8192 --concurrency 2
$PY tools/drafter/dump_taps.py --gen $D/gen/eval.jsonl --out $D/taps/round1/eval --max-len 8192 --limit 96
launch/stop.sh

# 4. build the trainer's offline files (CPU; deletes each dump once converted)
$PY tools/drafter/build_dataset.py --taps $D/taps/round1/train --out $D/ds/round1/train --delete-src
$PY tools/drafter/build_dataset.py --taps $D/taps/round1/eval  --out $D/ds/round1/eval  --delete-src

# 5. train (server down; 2 GPUs, FSDP2 SHARD_GRAD_OP; 3090s have no P2P)
NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 $SF train -c tools/drafter/configs/qwen4-w4a16-dflash2-ft.yaml
#   single GPU: append  deployment.trainer.nproc_per_node=1 training.accumulation_steps=16
#   round N:    append  run_id=qwen4-dflash2-ft-rN output_dir=$D/runs/qwen4-dflash2-ft-rN
#               initialization.checkpoint=$D/ckpt/r<N-1>-canonical data.hidden_states_path=$D/ds/roundN/train
#               data.eval_hidden_states_path=$D/ds/roundN/eval

# 6. export to the exact format vLLM loads (same names/dtypes/config.json as the RadixArk dir), plus the
#    canonical copy that seeds the next round. "-best" (max eval/simulated_acc_len) also exists next to "-latest".
$PY tools/drafter/convert_dflash2.py export --ckpt $D/runs/qwen4-dflash2-ft-r1/qwen4-dflash2-ft-r1-latest \
    --out ~/ai/models/qwen4-dflash2-ft-r1
$PY tools/drafter/convert_dflash2.py import --src ~/ai/models/qwen4-dflash2-ft-r1 --out $D/ckpt/r1-canonical

# 7. serve the fine-tuned drafter and measure (same commands for the baseline with no DRAFT_DIR, once)
FORCE=1 DRAFT_DIR=~/ai/models/qwen4-dflash2-ft-r1 launch/agent.sh
until curl -sf localhost:8020/v1/models >/dev/null; do sleep 5; done
python3 bench/spec_al_bench.py --n 40 --concurrency 8 --out results/drafter_ft/round1/spec_al_ft_r1_think.json
python3 bench/spec_al_bench.py --n 40 --concurrency 8 --no-thinking --out results/drafter_ft/round1/spec_al_ft_r1_nothink.json
python3 bench/decode_ab.py --label ft_r1 --reps 5 --out results/drafter_ft/round1/decode_ab_ft_r1.json
python3 tools/drafter/eval_al.py --n 24 --thinking both --out results/drafter_ft/round1/eval_al_ft_r1.json
launch/stop.sh
```

The same thing as one command: `ROUND=1 tools/drafter/round.sh` (phases `gen,dump,build,train,export,eval`,
re-runnable with `PHASES=...`; `DRY_RUN=1` prints every command; the eval phase measures the baseline drafter
first if `results/drafter_ft/baseline/` is empty). Note: `bench/decode_ab.py` takes `--reps`, not the `--runs` in
the study's section 7.

**Go / no-go** (study section 7): round 1 must lift prose AL on `decode_ab` (`prose_c1_greedy`) to >= 2.5 with
code AL (`code_c1_greedy`, `spec_al_bench` humaneval/mbpp) not below baseline minus the noise band (same build
measured 2.9-5.5 tokens/step across turns: compare >= 5 reps, report min/max). `eval_al.py` gives the held-out
in-distribution view per domain (chat = prose, code, agent) and thinking mode. If round 1 does not move prose AL,
stop and keep the content-aware fallback (DFlash2 for code, MTP-2 for prose).

## 2. Time and disk for one round (estimates)

Inputs: measured agent-profile AL runs give ~790 tokens/call thinking-on and ~314 thinking-off on MT-Bench
(`results/spec_al/agent_*_t0.json`, 2048 cap); aggregate 700-775 tok/s prose and 1,200-1,450 code at 8 streams;
prefill 6.2-9.9k tok/s. Our prompts ask for longer answers (cap 6144): assume ~1,000 completion + ~300 prompt
tokens per sample on the 60/25/15 mix, i.e. ~1,300 positions/sample.

| step | size | est. time |
|---|---|---|
| server boot (each) | | 3-6 min |
| generate 2.5M positions (~1,900 samples, ~1.9M completion tokens) | 40 MB jsonl | 40-60 min |
| eval generation (96 prompts, once) | | 2-3 min |
| tap dump 2.5M + 0.13M positions | 51 + 2.6 GB safetensors | 10-20 min (prefill 4-8k tok/s incl. D2H + writes; `DUMP_CONC=4` for bigger batches) |
| build dataset | same bytes, file by file | 3-6 min |
| train: ~1,900 samples x <=512 anchors x 8 slots ~ 7M block positions | ~4 GB run dir (final + best `training_state.pt`) | 25-40 min on 2 GPUs (study: 4-7k positions/s) + 2-5 min flex_attention compile; ~2x on 1 GPU |
| export + canonical copy | 2 x 0.79 GB | 1 min |
| eval: 2x spec_al_bench + decode_ab x5 + eval_al | | 15-25 min per drafter (+ the same once for the baseline) |
| **round total** | **peak ~60 GB** | **~2.5-3 h** (+0.5 h baseline once) |

Disk: 20,480 B of bf16 taps per position (5 x 2048 x 2) + 16 B ids/mask. `/home` had 80 GB free after this
session's setup (~5 GB used tonight: venv 5.7 GB reflinked with its uv cache, canonical checkpoint 0.75 GB, data
0.1 GB). Size `TOKEN_BUDGET` to free disk: `(free GB - 25) * 1e9 / 20500`. The study's 3.9M-position round needs
~105 GB free, so round 1 defaults to 2.5M. After judging a round: `rm -rf $D/ds/roundN $D/taps/roundN` (features are
regenerable from `$D/gen/roundN.jsonl`) and `rm -rf $D/runs/qwen4-dflash2-ft-rN` (keeps the exported drafter).

## 3. Tap-dump overlay (`patches/tapdump`)

**Use:** list it LAST in `OVERLAYS` (after `pov`) and set `QWEN4_TAP_DUMP_DIR` to a read-write mount;
`tools/drafter/serve_tapdump.sh` does both (reads the agent profile's overlay list from `launch/agent.sh`, mounts
`~/ai/data/drafter/tapdump` at `/tapdump-out`, passes it via `EXTRA_ENV`). The drafter must be configured
(`SPEC=dflash2`, the agent default): the overlay only records `aux_hidden_states`, which vLLM computes only when a
DFlash/EAGLE3 drafter asked for them. Unset `QWEN4_TAP_DUMP_DIR` (or no `ARMED` file): inert.

**What is captured:** for every forward on TP rank 0 while `<dir>/ARMED` exists, one file per non-empty
`query_start_loc` segment in `<dir>/chunks/`: `input_ids` int32, `positions` int64, `tap_19..tap_35` bf16
[n, 2048] = exactly the list `Qwen4ExpModel.forward` returns as `aux_hidden_states` (the `_t2w_aux_tap` of
`patches/dflash2/qwen4_dflash2_taps.diff`: `block_input.clone()` before each tapped layer in "mix" mode, including
the pov-pipelined path), metadata `layers`, `tap_mode`. vLLM's DFlash proposer feeds `torch.cat(aux, -1)`
([T, 10240]) to the drafter's `fc`; `dump_taps.py` stores the same concatenation per sample. Writes go through one
background thread behind a 2-deep queue (<= ~340 MB host RAM), files appear atomically and are chmod 0644 (the
container writes as root; safetensors creates 0600 files).

**Why prefill-only + client matching:** the model sees no request ids, and decode steps replay CUDA graphs (Python
never runs). `dump_taps.py` sends each sample's exact `prompt_token_ids + completion_token_ids` as a token prompt
with `max_tokens: 1` and a fresh `cache_salt` (no prefix-cache skip), assigns chunks to in-flight requests by
(start position, token ids), and writes a sample only when positions 0..N-1 are covered exactly once. Chunks it
cannot assign (startup dummy runs, other traffic) are deleted and counted (`unmatched_chunks`).

**The diff** (`tapdump.diff`, 2 hunks, lines marked `# [tapdump]`): a module-level `_TAPDUMP_DIR` + lazy
`_tapdump()` loader after `_T2W_TAP_MODE`, and one call after the layer loop of `Qwen4ExpModel.forward`
(before the PP check). It was cut against `patches/pov/model.py` sha256 `635b4f44...` (`base.sha256`,
`base_pov_model.py.orig`). When pov changes: `patches/tapdump/apply.sh` re-applies the diff to the current
`patches/pov/model.py` and byte-compiles the result in the image (`serve_tapdump.sh` runs it automatically when the
sha differs). If the hunks stop applying, paste the two blocks by hand: they only reference `aux_hidden_states`,
`input_ids`, `positions`, `query_start_loc`.

**Tap mode:** keep "mix". The A/B the study asked for (step 1) already exists: `streams_mean` gave MT-Bench AL 2.04
vs 2.82 for "mix" (thinking on, `results/spec_al/agent_streamsmean_think_t0.json` vs `agent_think_t0.json`).
`build_dataset.py` warns if a dataset mixes tap modes.

## 4. Trainer choices (and why)

- **SpecForge at the study's pin `4d1f47f7`** installed cleanly in a CPU venv (`uv`, Python 3.11, CUDA torch wheel so
  the same venv trains on the GPUs). No fallback trainer was needed.
- **Checkpoint conversion.** SpecForge rejects serving artifacts as training input. `convert_dflash2.py import`
  strips the serving-only fields (`use_gemma_norm`, `rope_is_neox_style`, `is_neox_style`,
  `attention_sink_bias`, `has_embed_tokens`, top-level `num_target_layers`, `dflash_config.{mask_token,
  num_target_layers, attention_sink_bias, attention_value_scale}`, `rope_*.use_fope`) only after checking each
  holds the value SpecForge's own SGLang exporter writes, then runs SpecForge's historical-checkpoint converter.
  `export` uses SpecForge's SGLang exporter and only drops the exporter's extra `"quantization_config": null` and
  restores the reference key order. Verified: RadixArk dir -> canonical -> serving gives a **byte-identical
  `model.safetensors` (sha256 `50dd263e...`) and `config.json` (`62812584...`)**, all 81 tensors bit-identical.
- **Same math as vLLM.** `tests/test_equivalence_cpu.py` transcribes vLLM's serving path (context `fc` ->
  `hidden_norm` -> per-layer k/v with k_norm + RoPE, block of anchor + 7 masks, conv prepare/finish around attention
  and MLP, causal sliding window 2048, selector lattice) and compares it with SpecForge's `DFlash2DraftModel` on the
  converted weights and real target embed/lm_head, fp32 CPU, random taps: final hidden rel. error 3.0e-5 (300-token
  context) and 1.1e-4 (2100 > window); identical top-16 candidates; selector lattice 3e-5 / 8e-5. A sliding window
  off by one would give 1.6e-2 / 3.3e-2. So the trainer optimizes the drafter vLLM actually runs.
- **Loss = the trainer's DFlash2 recipe**: hard-label CE on the gold tokens (here the target's own greedy output),
  exponential position weighting gamma 7, plus the strict unary top-16 selector CE (coefficient 1, warmup/ramp
  0.0005). That is the variant SpecForge's Qwen3.8 recipe reports as best for serving AL, and it needs no teacher
  logits. RadixArk's `0.1 CE + 0.9 L1` (`loss.terms.token.kind: ce_l1`) needs the target's per-position logits,
  i.e. the final normed hidden state as `target_last_hidden_states` in each record: +4 KB/position, a third capture
  tensor in the overlay, and a check of where the final norm sits. Not done; worth it only if round 1 works.
- **Hyper-parameters** (study section 7 step 5): lr 2e-4 cosine to 0, warmup 4%, 1 epoch, AdamW, wd 0, clip 1.0,
  bf16 with fp32 masters (`runtime: fsdp2`, SHARD_GRAD_OP over 2 GPUs), batch 1 x accumulation 8 x 2 ranks = 16
  samples/step (~120 steps/round), 512 anchors/sample (most response positions at our lengths; data, not compute,
  is the scarce resource), logits chunk 128 blocks with recompute, flex_attention. Frozen: both selector codebooks
  (127.1M); the selector's `hidden_projection`, `fc`, `hidden_norm`, all 5 layers and the final norm train
  (268.0M). Block 8, taps [19,23,27,31,35], selector 256/16 come from the checkpoint itself.
- **Data format**: one `.ckpt` per sample with `input_ids`, `loss_mask`, `hidden_states` [N, 10240] bf16 (what
  SpecForge's offline reader loads; checked with its own `load_feature_file` + `normalize_sample`). `loss_mask` = 1
  exactly on the target-generated tokens; prompts, dataset-written earlier assistant turns and tool results are 0.
  Anchors need two consecutive supervised tokens, so every training block starts on a response token, as at serving.
- **Memory**: per GPU ~10 GB expected (2.2 GB sharded optimizer state, 2 GB bound embed/lm_head, ~1 GB logits
  chunk, activations at 8192 tokens); not measured on GPU. The CPU real-dims run (layers 1-4 also frozen to fit
  6 GB RSS) peaked at 5.7 GB.

## 5. First GPU session: de-risk in ~15 minutes before committing a round

```bash
exec 9>/tmp/qwen4-gpu.lock; flock 9
FORCE=1 tools/drafter/serve_tapdump.sh; until curl -sf localhost:8020/v1/models >/dev/null; do sleep 5; done
# (a) token ids come back (ids_mode should be return_token_ids; "logprobs" = fallback, also fine)
python3 tools/drafter/gen_data.py --prompts $D/prompts/eval.jsonl --out /tmp/g.jsonl --limit 6 --concurrency 3
python3 -c "import json; [print(r['key'], r['ids_mode'], len(r['prompt_token_ids']), len(r['completion_token_ids']), r['finish_reason']) for r in map(json.loads, open('/tmp/g.jsonl'))]"
# (b) the overlay fires and coverage is exact (ok 6, fail 0); tap values finite and O(1-10)
$PY tools/drafter/dump_taps.py --gen /tmp/g.jsonl --out /tmp/taps --limit 6
$PY -c "from safetensors import safe_open; import glob; [print(f, (h:=safe_open(f,'pt').get_tensor('hidden_states')).shape, h.float().abs().mean().item(), h.isfinite().all().item()) for f in glob.glob('/tmp/taps/*.safetensors')]"
launch/stop.sh
```

(c) **The decisive check, offline, CPU is enough:** the UNTRAINED drafter's eval on our dumped held-out taps must
reproduce its served acceptance. Build `/tmp/ds` from (b) with `build_dataset.py`, then

```bash
CUDA_VISIBLE_DEVICES= SPECFORGE_DEVICE=cpu $SF train -c tools/drafter/configs/qwen4-w4a16-dflash2-ft.yaml \
  run_id=tapcheck output_dir=/tmp/tapcheck data.hidden_states_path=/tmp/ds data.eval_hidden_states_path=/tmp/ds \
  training.max_steps=1 training.learning_rate=1e-12 training.eval_interval=1 training.attention_backend=sdpa \
  training.runtime=fsdp2 deployment.trainer.nproc_per_node=1 model.use_liger_kernel=false model.use_fused_conv=false \
  training.frozen='[candidate_selector.predecessor_codebook,candidate_selector.successor_codebook,backbone.layers.1,backbone.layers.2,backbone.layers.3,backbone.layers.4]'
```

(the extra frozen layers only keep CPU RSS under 6 GB; on a GPU drop them and the CPU flags). `1 +
eval/simulated_acc_len` (expected accepted draft tokens per block, greedy) should land near the served AL of the
same domains (~2.3-2.8 prose, ~4.5-5.5 code). Near 1.0 means the taps, their order or the token alignment are
wrong: stop and debug before generating a round.

## 6. Verified tonight vs. needs a GPU

Verified on CPU:
- prompt pool built (dedup, bench decontamination, held-out split); stats in `prompts_meta.json`;
- `gen_data.py` (incl. resume, `--skip-from`, token-id fallback), `dump_taps.py` (chunk matching with batched
  segments, padded `query_start_loc`, chunked prefill, MRoPE-shaped positions, garbage forwards, truncation,
  resume) and `build_dataset.py` end to end against a mock server that drives the REAL `tapdump.hook`; every tap
  byte checked; SpecForge's loader reads the result (`tests/test_pipeline_cpu.py`);
- the patched `model.py` imports inside the pinned image (Python 3.14, CPU container) and `_tapdump()` writes
  correct chunks readable/deletable by the host user; `apply.sh` reproduces `model.py` and byte-compiles it;
  `serve_tapdump.sh` dry run mounts tapdump's `model.py` in place of pov's, `tapdump.py`, the rw dir and the env;
- checkpoint round trip byte-identical; SpecForge model == vLLM math on the real weights (section 4);
- `specforge train` with this config on CPU: tiny same-architecture model, 12 steps + eval, frozen codebooks
  bit-identical, every other tensor moved, export -> serving layout (same config keys/order, same tensor-name
  pattern) -> re-import -> re-export bit-identical (`tests/smoke_train_cpu.py`); and real dims (395M drafter, real
  target embed/lm_head, AdamW, 2 steps + eval, peak RSS 5.7 GB): finite loss, the expected tensors moved, export
  config byte-identical (`smoke_train_cpu.py --real`);
- `round.sh` dry run; `eval_al.py` against a mock `/metrics`.

Needs a GPU (in the order they would bite):
1. The hook runs in the live server: prefill forwards are eager there (no `support_torch_compile` on
   `Qwen4ExpModel`; prefill sizes exceed the CUDA-graph sizes), `query_start_loc` is the runner's padded buffer as
   read from `model_state.py`, TP rank 0 detection. `dump_taps.py` aborts after 60 s without chunks with a hint.
2. Whether the Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) returns `return_token_ids`; the fallback
   (`logprobs` + `return_tokens_as_token_ids` + chat-form `/tokenize`) is also untested live. Tool-call prompts
   (`tools`, assistant `tool_calls`, `tool` messages) rendering on this server: failures land in
   `<out>.errors.jsonl` and are skipped.
3. Dump throughput and the synchronous D2H copy cost per chunk; host RAM with the server up (client holds
   <= concurrency x 168 MB + queue 2 x 168 MB in the server).
4. Prefill-computed taps vs the decode-time taps the drafter sees when serving (different kernels: chunked vs
   recurrent GDN, QSA prefill vs decode, w8dense dequant-cuBLAS vs skinny int8): small numeric differences are
   expected and harmless; check (c) in section 5 catches anything larger.
5. Training on sm_86: flex_attention compile, Liger, the Triton grouped conv, FSDP2 over 2 GPUs without P2P
   (`NCCL_P2P_DISABLE=1`), memory and speed. Fallbacks: `training.attention_backend=sdpa`,
   `model.use_liger_kernel=false`, `model.use_fused_conv=false`, single GPU.
6. The exported drafter in vLLM: format is byte-for-byte the RadixArk layout, so loading should be identical; the
   agent profile still quantizes the drafter body to int8 at load (`QWEN4_DRAFT_BODY_W8=1`): optionally A/B with
   `EXTRA_ENV="-e QWEN4_DRAFT_BODY_W8=0"`. Since 2026-12-05 ~04:00 `patches/draftw8/env` also sets
   `QWEN4_DRAFT_VOCAB` (another agent's work: the drafter proposes only the 98,304 most frequent token ids). The
   trainer scores the full vocabulary, the server the trimmed one; this changes only proposals, never target
   outputs or taps, and baseline and fine-tuned drafter are measured under the same env, so the A/B stays fair.
   Record `patches/draftw8/env` with each result.
7. The effect itself: AL per domain after round 1, and code AL not regressing.

## 7. Things deliberately not done

- No change to existing files under `patches/` (the overlay table in `patches/README.md` could get a `tapdump` row
  under "Debugging only"), no commit.
- No GPU, no server, no container with GPUs; nothing was sent to the running server.
- perfectblend (6.3 GB, no licence field) not downloaded: the UltraChat/CodeFeedback/tool pool covers 2-3 rounds
  (24,000 prompts ~ 30M positions) and stays inside tonight's 25 GB budget.
- Prompt-side trimming: the drafter attends to the last 2048 context positions only, so taps older than 2048 tokens
  before the first response token are never read. Dropping them (RoPE is relative, so shifting positions is
  lossless) would save disk on long prompts; our prompts are mostly < 2K tokens, so not worth it yet.

## 8. Round 1 result (2026-12-05, overnight): no measurable gain, stopped

Pipeline worked end to end on the GPUs: 1,124 samples / 2.53M positions generated in 42 min (833 tok/s, 0 errors,
60% chat / 39% code / 1% tool tokens), taps dumped in 4.5 min (1,124 + 96 samples exact, 0 unmatched), dataset built,
trained (70 optimizer steps, 3.5 min on 2 GPUs, ~13 GB/GPU), exported, served. One fix: SpecForge refuses a plan whose
last step has an incomplete accumulation (562 micro-batches/rank vs 8), so `round.sh` now caps `training.max_steps`
at whole steps and stops if training produced no checkpoint.

Served A/B, same build and env (`results/drafter_ft/baseline/` vs `results/drafter_ft/round1/`):

| metric | baseline | round 1 |
|---|---|---|
| `decode_ab` prose c1 greedy AL (median [min-max] of 5) | 2.18 [2.13-2.25] | 2.21 [2.02-2.36] |
| `decode_ab` code c1 greedy AL | 4.78 [4.25-4.86] | 4.66 [4.59-4.77] |
| MT-Bench AL, thinking on / off (`spec_al_bench`) | 2.80 / 2.65 | 2.89 / 2.60 |
| HumanEval / GSM8K / MBPP AL, thinking on | 5.12 / 5.94 / 4.72 | 4.96 / 6.03 / 4.74 |
| held-out chat AL, thinking off / on (`eval_al`) | 2.52 / 2.61 | 2.55 / 2.56 |
| held-out code AL, off / on | 4.18 / 3.41 | 4.20 / 3.38 |
| held-out agent AL, off / on | 3.78 / 3.40 | 4.03 / 3.61 |

All within run-to-run noise except, possibly, the small agent set. Go/no-go (prose AL >= 2.5): **no-go**.

Offline, on the 96 held-out samples' taps (`eval/simulated_acc_len`, same scorer for all):

| drafter | eval loss | simulated AL |
|---|---|---|
| RadixArk drafter, untrained | 3.357 | 2.883 |
| round 1 (lr 2e-4, 70 steps), step 50 | 3.047 | 2.977 |
| lr 6e-4, 3 epochs: step 70 / 140 / 210 | 3.097 / 3.120 / 3.162 | 2.918 / 2.937 / 2.928 |

Training lowers the loss but moves the simulated AL by 1-3%, and more steps at a higher rate start to overfit. The
drafter was already trained against (nearly) this target; hard-label CE on 1M+ of our own tokens does not teach it
much more. What could still move it, untested: RadixArk's `0.1 CE + 0.9 L1` on the target's logits (needs the final
hidden state as a third tap, see section 4) and several times more data (the study's 3.9M+ positions per round, which
needs ~105 GB free). The cheaper path to agent prose speed is roadmap item 2 (DFlash2 for code, MTP-2 for prose).

Disk left behind (regenerable from `~/ai/data/drafter/gen/round1.jsonl`, 40 MB): `~/ai/data/drafter/ds/round1`
(~53 GB), `~/ai/data/drafter/runs/qwen4-dflash2-ft-r1` (7.5 GB), `~/ai/models/qwen4-dflash2-ft-r1` (0.8 GB). Not deleted
(`/home` was at 99%); the 3-epoch run's directory (12 GB, worse than round 1) was removed.
