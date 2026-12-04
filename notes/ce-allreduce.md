# TP2 copy-engine all-reduce (ceAR) for prefill-size tensors — sm_86, no P2P

`patches/hostar_ce/` = the `hostar` overlay plus `cear.py`: an all-reduce for **large** bf16 TP2
tensors that moves the two halves over the **DMA copy engines** instead of SM loads/stores. Small
messages (< 256 KB, hostar's cap) still go through the unchanged hostar path; CUDA graph capture and
anything above the ceAR cap stay on NCCL.

## How it works

Each rank splits the tensor into P pieces (10 by default, ~384 KB each). Per piece, on a *send stream*:

1. `cuMemcpyDtoHAsync_v2` — this rank's piece into its slot of a shared, `cuMemHostRegister`'ed
   /dev/shm buffer (the two processes map the same file, so a D2H write is immediately readable by
   the peer's copy engine);
2. `cuStreamWriteValue32` on the piece counter in host memory, ordered after that copy.

The peer's *recv stream* polls the counter with `cuStreamWaitValue32` (GPU front end — no SMs, no
kernel) and DMAs the piece in (`cuMemcpyHtoDAsync_v2`) **straight into the output tensor**. When every
piece has landed, one `out.add_(x)` on the compute stream does the sum: fp32 add, one bf16 rounding.
`a+b == b+a` and NCCL's two-rank ring does the same single fp32 add, so both ranks get a bit-identical,
NCCL-equal result.

Pieces alternate between the call's two host slots (parity), so back-to-back collectives can write
slot k+1 while the peer still reads slot k. Pieces give the overlap: the D2H of piece i+1 runs while
the H2D of piece i is in flight, so both PCIe directions are busy at once — the reason this beats
NCCL's SM-driven ring, which reaches only ~14 GB/s combined on this box.

Everything is issued through the driver API on explicit stream handles (2 ctypes calls per direction
per piece), not the PyTorch dispatcher: one call costs ~80 µs of host time, all of it overlapped with
~550 µs of GPU time.

## Correctness (patches/hostar_ce/test_ce.py, 2x RTX 3090, NCCL PG)

`torch.equal` vs NCCL, both ranks, input unchanged:

| size | 0.5 MB | 2 MB | 4.5 MB | 8 MB | 16 MB | 32 MB |
|---|---|---|---|---|---|---|
| pieces 2,3,4,6,8,10,12,16 | ok | ok | ok | ok | ok | ok |

Also ok: `out=` form; 60 back-to-back calls with interleaved sizes/piece counts (parity/race hunt);
`eligible()` False inside CUDA graph capture, True outside; dispatch unit test (`hostar` first, ceAR
second, None → NCCL); and the real glue end to end — `_init_ce_collective()` on a gloo cpu group
(creates, broadcasts and unlinks the /dev/shm file, both ranks) followed by `_host_ar_dispatch()` +
`all_reduce`, bit-exact.

## Timings (us per call, 20 iters after warmup, both ranks)

`NCCL` = `torch.distributed.all_reduce(x.clone())` (same ring kernel the server uses). `used` =
pieces the shipped adaptive rule picks; the per-piece columns are the tuning sweep.

| size | NCCL | used | ceAR (used) | ceAR p2 | p3 | p4 | p6 | p8 | p10 | p12 | p16 | gain (used) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 MB | 112.7 | 2 | **90.6** | 87.4 | 91.3 | 91.4 | 89.7 | 88.3 | 90.6 | 86.9 | 89.3 | 20 % |
| 2.0 MB | 304.5 | 6 | **268.4** | 297.3 | 281.9 | 277.2 | 267.2 | 267.0 | 268.4 | 270.2 | 267.5 | 12 % |
| 4.5 MB | 626.1 | 10 | **554.3** | 636.7 | 589.9 | 574.8 | 565.1 | 552.4 | 554.3 | 554.8 | 554.5 | 12 % |
| 8.0 MB | 1079.6 | 10 | **935.4** | 1113.4 | 1024.9 | 982.8 | 957.2 | 938.5 | 935.4 | 955.7 | 928.0 | 13 % |
| 16 MB | 2131.7 | 10 | **1785.9** | 2164.4 | 2006.9 | 1910.2 | 1836.5 | 1802.7 | 1785.9 | 1790.0 | 1821.6 | 16 % |
| 32 MB | 4204.9 | 10 | **3463.9** | 4340.9 | 3967.1 | 3759.4 | 3585.4 | 3498.8 | 3463.9 | 3427.0 | 3434.2 | 18 % |

Run-to-run noise on these is ±10 µs (±20 µs at 32 MB); p8/p10/p12 at 4.5 MB are within 2 % of each
other, p4/p6 are clearly worse (pipeline fill), and p10 is the best column overall. The earlier NCCL
4.5 MB datasheet number was 627 µs, and the SM-hostar large bench was 720 µs there.

**Does it beat NCCL at 4.5 MB?** Yes: 554 µs vs 626 µs (11.5 %; across the runs of this session
546–555 µs vs 624–640 µs = 11–14 %), i.e. ~70–85 µs saved per dominant prefill all-reduce. On the
16K-token trace (1176 ARs of 4.5 MB, 768 ms of the 2.19 s prefill) that is ~85 ms, ≈ 4 % of prefill
wall, if the host keeps up.

Ceiling check: concurrent D2H+H2D of one 4.5 MB buffer pair takes 420 µs on these x8 gen4 links
(2964 µs at 32 MB) — 21.5 GB/s combined, identical in one process and in both ranks. ceAR is therefore
at 420/554 = 76 % of the copy-engine ceiling at 4.5 MB (87 % at 32 MB); the remainder is the per-piece
D2H→flag→H2D semaphore round trip (one per piece, ~5 µs). Splitting the pieces further trades that
against the one-piece pipeline lag: measured optimum 8–12 pieces, hence 384 KB/10.

## Tuning knobs (defaults = what the overlay ships)

| env | default | meaning |
|---|---|---|
| `VLLM_CE_ALLREDUCE` | `1` in this overlay | enable the path (off in code) |
| `VLLM_CE_ALLREDUCE_MAX_BYTES` | 64 MB | largest tensor routed here (4 host slots + that much /dev/shm) |
| `VLLM_CE_ALLREDUCE_PIECES` | 10 | max pieces; a call uses ~nbytes/384 KB, min 2 |
| hostar cap | 256 KB | below it `hostar` runs, not ceAR; above `MAX_BYTES` → NCCL |

Host cost per call: 81 µs to enqueue (NCCL: 12.8 µs); the GPU is busy ~550 µs at 4.5 MB, so it is
hidden, but it is the reason the piece count is not pushed higher. `/dev/shm` needs 4 ×
`VLLM_CE_ALLREDUCE_MAX_BYTES` (256 MB at the default cap; serve.sh passes `--shm-size 16g`).

## How to enable

`OVERLAYS=hostar_ce launch/serve.sh` — `patches/hostar_ce/env` sets `VLLM_HOST_ALLREDUCE=1` and
`VLLM_CE_ALLREDUCE=1`; `mounts.txt` overrides the image's `cuda_communicator.py` and mounts
`hostar.py` + `cear.py` at `/hostar`. `OVERLAYS=hostar` is untouched (its files and `stock.diff` are
unchanged). Both ranks fall back to NCCL together if either cannot import, allocate the /dev/shm file
or register it, and never during CUDA graph capture (`torch.cuda.is_current_stream_capturing()`).

Test (does not start a server):

```
flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g \
  -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 -e HOSTAR_BUILD_DIR=/b \
  -v ~/.cache/qwen4-w4a16/hostar-bench:/b -v $PWD/patches/hostar_ce:/hostar:ro \
  -v $PWD/patches/hostar_ce/cuda_communicator.py:/usr/local/lib/python3.14/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py:ro \
  --entrypoint python3 vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 /hostar/test_ce.py
```

## Not done / next

- Eager only. Captured decode graphs keep NCCL; prefill is eager, so this is where it matters.
- No overlap with the following GEMM: the collective is still a barrier on the compute stream. The
  pieces are independent, so a consumer that could start on piece 0 would hide more of it.
- Per-piece semaphore cost (~5 µs) is the remaining gap to the DMA ceiling; one host-side C++ launcher
  instead of 4 ctypes calls per piece would cut both that and the 80 µs host cost.
