# Contributing

Help is welcome: benchmark reports from other cards, bug reports, optimization ideas, and patches.
Open problems are listed in the README's [Roadmap](README.md#roadmap--help-wanted).

## The cheapest useful contribution: numbers from your machine

Start a profile, run `bash bench/run_suite.sh mylabel` (or only `bench/decode_ab.py` and `bench/agent_stream.py`),
and open a **Benchmark report** issue with the output of `bash tools/env_report.sh`. Other GPUs (3090 Ti, A5000,
A6000, 4090), NVLink pairs, stock cards without gpu-unlock, and other power limits are all missing today.

## How the repo is put together

- `launch/serve.sh` mounts the files of each overlay in `patches/` read-only over the pinned image
  (`launch/image.env`). Overlays replace **whole files**, so they only fit that exact image build.
  `patches/README.md` lists them.
- Every behaviour change sits behind an overlay or an environment switch (the overlay's `env` file, or the
  `launch/serve.sh` header).
- Each overlay keeps `stock.sha256` (the image file it replaces) and `stock.diff` (its change).
- `bench/` has everything the README numbers come from; `results/` holds the raw JSON (`results/README.md`).
- `REPORT.md` is the long write-up; `notes/` has the per-topic engineering notes.

## Ground rules for patches

1. **The served checkpoint stays as built** (`quant/`). On-the-fly transforms such as `w8dense` are fine if they
   pass the quality gate and have a switch; say clearly when a change touches numerics beyond summation order.
2. **Measure A/B on the same machine and image**, back-to-back boots. `scripts/matrix.sh` runs a reduced suite per
   config; `scripts/steptime.py` gives the decode step time, which is steadier than tok/s because it does not move
   with speculative acceptance. Run-to-run noise is ~0.05 ms per step and ~0.5% on cold TTFT; DFlash2 single-stream
   numbers can move ±25% with acceptance.
3. **Quality gate** (the PR template has the checklist): NLL within 0.976-0.987 on `bench/nll.py`, tool-call parity
   PASS, needles 3/3, and `DET=1` bit-exactness (`bench/det_check.py`) for kernel changes on the main path.
   Kernel rewrites should come with a standalone test against the stock kernel or an fp64 reference.
4. **New switches default to the old behaviour** until they pass the gate on the profiles they touch.
5. Keep changes small and in the style of the file they touch. One PR per idea.

## Practical notes

- One server at a time: a server pins ~45 GB of host RAM (the n-gram table plus staging) and loading peaks
  around 50 GB. `launch/serve.sh` refuses to start a second one or start with too little free RAM.
- Serialize GPU work with `flock /tmp/qwen4-gpu.lock`. `scripts/fullsuite.sh` takes the lock itself, so do not wrap
  it in another `flock` (it would wait on itself).
- Delete `~/.cache/qwen4-w4a16/triton` after changing a Triton kernel if you see stale behaviour.
- Check the GEMM rate before benchmarking prefill (`tools/gemm_tflops.py`; see the README's gpu-unlock note).

## License

By contributing you agree your contribution is licensed under Apache-2.0, like the rest of the repo.
