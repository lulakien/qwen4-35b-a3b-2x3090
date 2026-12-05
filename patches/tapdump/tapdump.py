"""[tapdump] Prefill tap dump for DFlash2 drafter training (imported by the overlay's model.py only when
QWEN4_TAP_DUMP_DIR is set; mounted at /tapdump/tapdump.py).

While ``$QWEN4_TAP_DUMP_DIR/ARMED`` exists, every target forward on TP rank 0 writes one safetensors file per
non-empty request segment of the flattened batch (``query_start_loc``) to ``$QWEN4_TAP_DUMP_DIR/chunks/``:

    input_ids  int32 [n]        the segment's token ids
    positions  int64 [n]        their sequence positions (a prefill chunk of a longer prompt starts > 0)
    tap_<L>    bf16  [n, 2048]  the DFlash2 tap of target layer L, i.e. exactly the aux_hidden_states the
                                drafter consumes at serving time (``_t2w_aux_tap``: block_input before layer L,
                                QWEN4_DFLASH_TAP mode "mix" by default), one entry per tapped layer
    metadata   layers (JSON list, in fc-concatenation order), tap_mode, pid, segment index

Files are written by one background thread (atomic rename from ``.<name>.tmp``) behind a bounded queue, so
host memory stays below QUEUE x one chunk (QWEN4_TAP_DUMP_QUEUE, default 2; 8192 tokens x 5 taps = 168 MB).
File names sort chronologically: ``<ms since epoch>-<pid>-<counter>.safetensors``.

The model knows no request ids: tools/drafter/dump_taps.py assigns segments to its in-flight requests by
(start position, token ids) and checks full coverage. It sends prompt-only requests (max_tokens 1, a unique
cache_salt so the prefix cache never skips a chunk). Decode steps that run as CUDA-graph replays never reach
this Python code; the client rejects any sample whose positions are not covered exactly once.
"""
import itertools
import json
import logging
import os
import queue
import threading
import time

import torch

log = logging.getLogger("tapdump")

DUMP_DIR = os.environ["QWEN4_TAP_DUMP_DIR"]
ARMED = os.path.join(DUMP_DIR, "ARMED")
CHUNKS = os.path.join(DUMP_DIR, "chunks")
TAP_MODE = os.environ.get("QWEN4_DFLASH_TAP", "mix")
_QUEUE: "queue.Queue" = queue.Queue(maxsize=max(1, int(os.environ.get("QWEN4_TAP_DUMP_QUEUE", "2"))))
_COUNTER = itertools.count()
_STATE = {"thread": None, "rank0": None, "warned": set(), "written": 0}


def _warn_once(key, msg, *args):
    if key not in _STATE["warned"]:
        _STATE["warned"].add(key)
        log.warning("tapdump: " + msg, *args)


def _is_rank0():
    if _STATE["rank0"] is None:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            _STATE["rank0"] = get_tensor_model_parallel_rank() == 0
        except Exception:  # noqa: BLE001  (no TP group: single process, e.g. the CPU test)
            _STATE["rank0"] = True
    return _STATE["rank0"]


def _writer():
    from safetensors.torch import save_file

    while True:
        name, tensors, meta = _QUEUE.get()
        try:
            os.makedirs(CHUNKS, exist_ok=True)
            tmp = os.path.join(CHUNKS, f".{name}.tmp")
            save_file(tensors, tmp, metadata=meta)
            os.chmod(tmp, 0o644)  # safetensors creates 0600 files; the container's root writes, the host user reads
            os.replace(tmp, os.path.join(CHUNKS, name))
            _STATE["written"] += 1
        except Exception as e:  # noqa: BLE001  never take the server down; the client sees the gap
            _warn_once(("write", type(e).__name__), "chunk write failed: %r", e)
        finally:
            _QUEUE.task_done()


def _ensure_writer():
    if _STATE["thread"] is None:
        t = threading.Thread(target=_writer, name="tapdump-writer", daemon=True)
        t.start()
        _STATE["thread"] = t
        log.warning("tapdump: armed, writing taps to %s (tap mode %s)", CHUNKS, TAP_MODE)


def flush(timeout_s=None):
    """Wait for queued chunks to reach disk (tests; the server never calls this)."""
    t0 = time.time()
    while _QUEUE.unfinished_tasks:
        if timeout_s is not None and time.time() - t0 > timeout_s:
            return False
        time.sleep(0.01)
    return True


def hook(model, input_ids, positions, query_start_loc, aux):
    if not os.path.exists(ARMED):
        return
    if torch.compiler.is_compiling():
        _warn_once("compile", "called under torch.compile; not dumping")
        return
    if input_ids is not None and input_ids.is_cuda and torch.cuda.is_current_stream_capturing():
        return  # CUDA-graph capture: data is not real and replays never run this code
    if not _is_rank0():
        return
    if input_ids is None or query_start_loc is None or not aux:
        _warn_once("inputs", "input_ids/query_start_loc/aux missing; not dumping")
        return
    _ensure_writer()
    layers = [int(x) for x in getattr(model, "aux_hidden_state_layers", ())]
    if len(layers) != len(aux):
        _warn_once("layers", "aux_hidden_state_layers %s vs %d taps; naming taps by index", layers, len(aux))
        layers = list(range(len(aux)))
    pos = positions[0] if positions.dim() == 2 else positions  # MRoPE [3, T]: text rows are identical
    qsl = [int(x) for x in query_start_loc.tolist()]
    ids_cpu = input_ids.to("cpu", torch.int32)
    pos_cpu = pos.to("cpu", torch.int64)
    meta_base = {"layers": json.dumps(layers), "tap_mode": TAP_MODE, "pid": str(os.getpid()),
                 "dtype": str(aux[0].dtype).removeprefix("torch.")}
    for i in range(len(qsl) - 1):
        s, e = qsl[i], qsl[i + 1]
        if e <= s or e > ids_cpu.shape[0]:
            continue
        tensors = {"input_ids": ids_cpu[s:e].contiguous(), "positions": pos_cpu[s:e].contiguous()}
        for layer, h in zip(layers, aux):
            tensors[f"tap_{layer}"] = h[s:e].to("cpu").contiguous()
        name = f"{int(time.time() * 1000):013d}-{os.getpid()}-{next(_COUNTER):08d}.safetensors"
        _QUEUE.put((name, tensors, dict(meta_base, segment=str(i))))  # blocks if the writer falls behind
