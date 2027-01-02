# Host RAM: the n-gram table at its exact size, and the table on disk (2027-01-02)

A server used to take about 42 GiB of host RAM. About 14 GiB of that was rounding.

**Cause.** The n-gram table is 2x 9.54 GiB, pinned so the GPUs can read it directly. PyTorch's pinned-memory allocator rounds every
block up to a power of two (asking for 600 MiB takes 1,024 MiB), so each half took 16 GiB.

**Fix** (`patches/pleram`, in all three profiles). The table is allocated with the driver's `cuMemHostAlloc` at its exact size: the same kind
of memory, without the rounding. If that call fails, it falls back to PyTorch. Off: `EXTRA_ENV=-e,QWEN4_PLE_EXACT=0`.

Alone, one GPU (`patches/pleram/run_test.sh`): 9.5 GiB takes 9.42 GiB of RAM instead of 16.29; looking up 512 tokens takes 237 us (236 before).

In the server (agent profile, one run each, `results/r7_ple_*`). "Use" is the drop in available RAM plus the growth in swap for the whole PC,
logged every second from before the start to the end of the test:

| | old | exact size | `ENGRAM=disk` |
|---|---|---|---|
| peak use, RAM + swap | 41.7 GiB | **27.4 GiB** | **8.6 GiB** |
| 5 recorded sessions, 1 chat, end to end | 406 tok/s | 405 | 384 (-5%) |
| 158 recorded turns, 4 chats, per chat | 198 tok/s | 197 | 180 (-9%) |
| cold 64K prompt | 4.98 s | 5.01 s | 5.22 s (+5%) |
| follow-up turn, median wait, 1 chat | 118 ms | 116 ms | 128 ms |
| `DET=1`, against old | - | 5,499 / 5,499 positions bit-identical | 5,499 / 5,499 |

The `DET=1` servers peaked at 41.6, 28.2 and 8.2 GiB.

**Disk mode** reads the rows it needs from the checkpoint files each step. The files' page cache was dropped before that server started.
Linux keeps recently read rows in free RAM and gives that RAM back when something else needs it. Not tested: a slow SSD, or a PC under memory pressure.

`launch/serve.sh` now asks for 30 GiB of available RAM with `pleram`, 12 with `ENGRAM=disk` and 45 without either (`MIN_HOST_GIB` overrides).
