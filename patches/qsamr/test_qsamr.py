#!/usr/bin/env python3
"""Checks for the qsamr overlay (qsa86 + multi-row prefill kernel) on sm_86.

Run in the pinned image with patches/qsamr/qsa.py mounted over ops/qsa.py and
QWEN4_QSA86=1 (dev/run.sh does both; it also mounts patches/qsa86 at /k86):

  dev/run.sh /k/test_qsamr.py [--quick] [--dump '/k/capture/dumps/*.pt']

1. dispatch: with QWEN4_QSAMR unset every _select_config decision equals the
   qsa86 file's and _use_qsamr is False everywhere; with QWEN4_QSAMR=1 only
   prefill calls with rows >= min_rows take the multi-row path, and the public
   wrapper is bitwise equal to the explicit launch on each side of the
   threshold.
2. accuracy vs an fp64 reference for qsa86 split-K and multi-row, over row
   counts x contexts (dense causal prefix below position 2048, sparse 16K/64K),
   multi-request batches and captured dumps.
3. determinism: repeated calls bitwise equal; bitwise invariance to the order
   of the top-k ids (sorted / descending / shuffled); sha256 of a fixed case
   for cross-process comparison.
"""

import argparse
import glob
import hashlib
import importlib.util
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_qsamr as C  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q  # noqa: E402


def set_qsamr(on: bool):
    if on:
        os.environ["QWEN4_QSAMR"] = "1"
    else:
        os.environ.pop("QWEN4_QSAMR", None)
    Q._is_qsamr.cache_clear()
    Q._qsamr_params.cache_clear()


def check_dispatch():
    path = "/k86/qsa.py"
    spec = importlib.util.spec_from_file_location("qsa86_ref", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    n = 0
    for rows in range(1, 8193):
        for prefill in (False, True):
            for fp8 in (False, True):
                for kvh in (1, 2):
                    a = Q._select_config(rows, kvh, prefill, C.WIDTH, fp8)
                    b = ref._select_config(rows, kvh, prefill, C.WIDTH, fp8)
                    assert a == b, (rows, prefill, fp8, kvh, a, b)
                    n += 1
    print(f"dispatch: {n} _select_config decisions identical to qsa86", flush=True)

    k = torch.empty((4, 16, 1, 256), dtype=torch.bfloat16, device=C.DEV)
    bt = torch.zeros((1, C.TABLE_WIDTH), dtype=torch.int32, device=C.DEV)
    min_rows = Q._qsamr_params()[0]

    def use(rows, prefill, fp8=False, vc=None):
        q = torch.empty((rows, 8, 256), dtype=torch.bfloat16, device="meta")
        return Q._use_qsamr(q, k, bt, prefill, fp8, vc, C.COMPRESS)

    for on in (False, True):
        set_qsamr(on)
        for rows in range(1, 8193):
            for prefill in (False, True):
                want = on and prefill and rows >= min_rows
                assert use(rows, prefill) == want, (on, rows, prefill)
                assert not use(rows, prefill, fp8=True)
                assert not use(rows, prefill, vc=torch.empty(1))
    set_qsamr(False)
    print(f"dispatch: _use_qsamr off without env; with env exactly prefill rows >= {min_rows}",
          flush=True)

    # wrapper on both sides of the threshold: env on == qsamr launch above,
    # == the env-off (qsa86) wrapper below; env off == qsa86 everywhere.
    for rows in (min_rows - 1, min_rows, 4096):
        t = C.build(rows, 16384)
        set_qsamr(False)
        C.run_wrapper(t)
        torch.cuda.synchronize()
        off = t["out"].clone()
        if rows >= 513:  # qsa86's own prefill config (16, 1, 4)
            C.run_stock(t)
            torch.cuda.synchronize()
            assert torch.equal(off, t["out"]), rows
        set_qsamr(True)
        C.run_wrapper(t)
        torch.cuda.synchronize()
        on = t["out"].clone()
        if rows >= min_rows:
            C.run_mr(t)
            torch.cuda.synchronize()
            assert torch.equal(on, t["out"]), rows
        else:
            assert torch.equal(on, off), rows
    set_qsamr(False)
    print("dispatch: wrapper == explicit launch (qsamr above threshold, qsa86 below / env off)",
          flush=True)


def check_warmup():
    """With QWEN4_QSAMR=1 the image's warmup also compiles the qsamr kernels,
    and a real prefill call afterwards compiles nothing new."""
    set_qsamr(True)
    t = C.build(4096, 16384)

    def ncompiled():
        n = 0
        for k in (Q._qsamr_union_kernel, Q._qsamr_attention_kernel):
            for dc in k.device_caches.values():
                n += len(dc[0])
        return n

    for k in (Q._qsamr_union_kernel, Q._qsamr_attention_kernel):
        for dc in k.device_caches.values():
            dc[0].clear()
    warmed = Q.warmup_qsa_sparse_paged_attention(
        t["kv"], t["block_table"], num_query_heads=C.NUM_Q_HEADS,
        block_topk=C.BLOCK_TOPK, compress_ratio=C.COMPRESS)
    assert any(w[0] == "qsamr" for w in warmed), warmed
    before = ncompiled()
    C.run_wrapper(t)
    torch.cuda.synchronize()
    after = ncompiled()
    set_qsamr(False)
    print(f"warmup: {[w for w in warmed if w[0] == 'qsamr']} compiled {before} kernels; "
          f"a real call added {after - before}", flush=True)
    assert after == before


def accuracy(t, label, table):
    ref = C.ref_fp64(t)
    C.run_stock(t)
    torch.cuda.synchronize()
    s = C.err(t["out"], ref)
    C.run_mr(t)
    torch.cuda.synchronize()
    m = C.err(t["out"], ref)
    row = (label, t["q"].shape[0], s["max_abs"], m["max_abs"], s["rms"], m["rms"], s["ref_rms"])
    table.append(row)
    print(f"{label:>26} rows={row[1]:5d}  max|err| qsa86 {row[2]:.3e} mr {row[3]:.3e}   "
          f"rms qsa86 {row[4]:.3e} mr {row[5]:.3e}   (ref rms {row[6]:.3e})", flush=True)
    # same range: multi-row error within 1.5x of split-K's, plus one bf16 ulp slack
    assert m["max_abs"] <= max(1.5 * s["max_abs"], s["max_abs"] + 2 ** -9), row
    assert m["rms"] <= 1.25 * s["rms"] + 1e-6, row
    del ref


def determinism(rows=4096, ctx=65536):
    outs = []
    for order in ("sorted", "desc", "shuffle"):
        t = C.build(rows, ctx, order=order)
        reps = []
        for _ in range(5):
            t["out"].fill_(0)
            C.run_mr(t)
            torch.cuda.synchronize()
            reps.append(t["out"].clone())
        assert all(torch.equal(reps[0], r) for r in reps[1:]), order
        outs.append(reps[0])
        # qsa86 split-K depends on the id order (fp32 accumulation order)
        C.run_stock(t)
        torch.cuda.synchronize()
        outs.append(t["out"].clone())
    # fallback_pct=1: every block goes through split-K == qsa86 bit for bit
    C.run_mr(t, "8/64/4/1/4/1")
    torch.cuda.synchronize()
    assert torch.equal(t["out"], outs[5])
    mr_inv = torch.equal(outs[0], outs[2]) and torch.equal(outs[0], outs[4])
    st_inv = torch.equal(outs[1], outs[3]) and torch.equal(outs[1], outs[5])
    assert mr_inv
    h = hashlib.sha256(outs[0].view(torch.int16).cpu().numpy().tobytes()).hexdigest()
    print(f"determinism: 5x repeat bitwise equal; id-order invariant: mr {mr_inv}, "
          f"qsa86 {st_inv}; all-fallback == qsa86 bitwise; sha256(mr {rows}@{ctx}) = {h[:16]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dump", default="")
    ap.add_argument("--skip-dispatch", action="store_true")
    args = ap.parse_args()
    assert torch.cuda.get_device_capability() == (8, 6)
    if not args.skip_dispatch:
        check_dispatch()
        check_warmup()
    table = []
    rows_list = (600, 1088, 4096, 7616) if not args.quick else (600, 4096)
    for ctx in ("dense", 16384, 65536):
        for rows in rows_list:
            c = rows if ctx == "dense" else ctx
            accuracy(C.build(rows, c), f"synth@{ctx}", table)
    accuracy(C.build(4096, 65536, sel="random"), "random@64K", table)
    accuracy(C.build(4096, 65536, qscale=4.0), "synth@64K q*4 (peaky)", table)
    accuracy(C.build(3000, 20000, requests=3), "3 requests @~20K", table)
    accuracy(C.build(1500, 1500, requests=5), "5 requests dense", table)
    for p in sorted(glob.glob(args.dump)) if args.dump else []:
        t = C.load_dump(p)
        accuracy(t, t["name"][:26], table)
        del t
        torch.cuda.empty_cache()
    determinism()
    print("ALL OK")


if __name__ == "__main__":
    main()
