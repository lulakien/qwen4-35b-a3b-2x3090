#!/usr/bin/env python3
"""QSA sparse paged attention microbenchmark for sm_86 (2x RTX 3090, TP2 rank 0).

Calls the image's own Triton kernels in vllm.models.qwen4_exp.nvidia.ops.qsa with
the geometry the server produces on one TP2 rank:

    8 query heads, 1 KV head (group 8), head_dim 256, page 16 tokens,
    compress ratio 4, indexer budget 2048 tokens -> top-512 compressed blocks,
    selection width 2051 columns, bf16 paged KV cache.

Inputs are synthetic but valid: random distinct compressed block ids per row
(the tail columns come from the row position, as in qsa_selected_tokens), a
logical->physical page permutation in the block table, and the real page stride
of the QSA KV cache ([pages, 1, 16, 2*256] bf16, so key stride(1) == 512).

Configs are timed interleaved (one replay of every config per outer iteration,
median per config, launch cost amortised over --reps in-graph calls) so clock or
neighbour drift hits every config equally.

spec: block_n/warps[/splits[/stages[/merge_warps]]]
"""

import argparse
import fcntl
import json
import os
import statistics
import time

import torch
import triton

from vllm.models.qwen4_exp.nvidia.ops import qsa as Q
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width

NUM_Q_HEADS = 8
NUM_KV_HEADS = 1
HEAD_DIM = 256
PAGE = 16
GROUP = 8
COMPRESS = 4
BLOCK_TOPK = 512
WIDTH = qsa_selection_width(BLOCK_TOPK, COMPRESS)  # 2051
TABLE_WIDTH = 16384  # max_model_len 262144 / page 16, fixed for the server
SCALE = HEAD_DIM**-0.5
DEV = torch.device("cuda")


# --------------------------------------------------------------------------- inputs
def build(rows: int, ctx: int, seed: int = 0, pattern: str = "random") -> dict:
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    pages = ctx // PAGE
    assert pages <= TABLE_WIDTH and rows <= ctx
    kv = torch.randn(
        (pages, NUM_KV_HEADS, PAGE, 2 * HEAD_DIM),
        generator=g,
        device=DEV,
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv.transpose(1, 2).split(HEAD_DIM, dim=-1)
    perm = torch.randperm(pages, generator=g, device=DEV).to(torch.int32)
    block_table = torch.zeros((1, TABLE_WIDTH), dtype=torch.int32, device=DEV)
    block_table[0, :pages] = perm
    positions = torch.arange(ctx - rows, ctx, dtype=torch.int64, device=DEV)
    indices = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32, device=DEV)
    # Distinct ascending block ids, drawn from the smallest visible count in the
    # chunk so every id is valid for every row (production topk order).
    chunk = 128
    for i in range(0, rows, chunk):
        j = min(i + chunk, rows)
        vis = min(int((int(positions[i]) + 1) // COMPRESS), BLOCK_TOPK)
        if vis <= 0:
            continue
        k = min(BLOCK_TOPK, vis)
        if pattern == "window":
            # One contiguous top-k window per row: the locality a clustered
            # real selection has (all rows of a chunk reuse the same pages).
            start = torch.randint(
                0, vis - k + 1, (j - i, 1), generator=g, device=DEV
            )
            ids = (start + torch.arange(k, device=DEV)[None, :]).to(torch.int32)
        else:
            scores = torch.rand((j - i, vis), generator=g, device=DEV)
            ids = scores.topk(k, dim=1).indices.to(torch.int32)
            ids, _ = ids.sort(dim=1)
        indices[i:j, :k] = ids
    q = torch.randn((rows, NUM_Q_HEADS, HEAD_DIM), generator=g, device=DEV, dtype=torch.bfloat16)
    gate = torch.randn((rows, NUM_Q_HEADS, HEAD_DIM), generator=g, device=DEV, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    return {
        "rows": rows,
        "ctx": ctx,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "indices": indices,
        "block_table": block_table,
        "token_to_req": torch.zeros(rows, dtype=torch.int32, device=DEV),
        "positions": positions,
        "q": q,
        "gate": gate,
        "out": out,
        "ws": {},
    }


def ws(t: dict, splits: int):
    if splits == 1:
        return t["out"], t["out"]
    if splits not in t["ws"]:
        rows = t["rows"]
        t["ws"][splits] = (
            torch.empty((splits, rows, NUM_Q_HEADS, HEAD_DIM), dtype=torch.float32, device=DEV),
            torch.empty((splits, rows, NUM_Q_HEADS), dtype=torch.float32, device=DEV),
        )
    return t["ws"][splits]


# --------------------------------------------------------------------------- launch
def stock_knobs(t: dict, prefill: bool) -> tuple[int, int, int, int, int]:
    block_n, warps, _tiles, splits = Q._select_config(
        t["rows"], NUM_KV_HEADS, prefill, WIDTH, False
    )
    return block_n, warps, splits, 2, 2


def make_launch(t, block_n, warps, splits_t, stages=2, merge_warps=2):
    """(full, kernel_only, merge_only, splits) closures mirroring _qsa_sparse_paged_splitk."""
    rows = t["rows"]
    num_tiles = triton.cdiv(WIDTH, block_n)
    splits = min(splits_t, num_tiles)
    partial_output, partial_lse = ws(t, splits)
    k_cache, v_cache = t["k_cache"], t["v_cache"]
    indices, block_table, token_to_req, positions = (
        t["indices"],
        t["block_table"],
        t["token_to_req"],
        t["positions"],
    )
    q, gate, out = t["q"], t["gate"], t["out"]

    def kernel_only():
        Q._qsa_sparse_paged_gqa_splitk_kernel[(rows, NUM_KV_HEADS, splits)](
            q,
            k_cache,
            v_cache,
            indices,
            positions,
            block_table,
            token_to_req,
            partial_output,
            partial_lse,
            out,
            SCALE,
            1.0,
            gate,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            indices.stride(0),
            positions.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            rows,
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=WIDTH,
            BLOCK_TOPK=BLOCK_TOPK,
            COMPRESS_RATIO=COMPRESS,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=GROUP,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_Q_HEADS,
            NUM_SPLITS=splits,
            NUM_TILES=num_tiles,
            BLOCK_M=GROUP,
            BLOCK_N=block_n,
            PHYSICAL_BLOCK_STRIDE=0,
            num_warps=warps,
            num_stages=stages,
            launch_pdl=False,
        )

    def merge_only():
        Q._qsa_merge_splitk_kernel[(rows, NUM_Q_HEADS)](
            partial_output,
            partial_lse,
            out,
            gate,
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            rows,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_Q_HEADS,
            NUM_SPLITS=splits,
            BLOCK_SPLITS=triton.next_power_of_2(splits),
            num_warps=merge_warps,
            num_stages=1,
            launch_pdl=False,
        )

    def full():
        kernel_only()
        if splits > 1:
            merge_only()

    return full, kernel_only, (merge_only if splits > 1 else None), splits


def wrapper_fn(t: dict, prefill: bool):
    def go():
        Q.qsa_sparse_paged_attention(
            t["q"],
            t["k_cache"],
            t["v_cache"],
            t["indices"],
            t["block_table"],
            t["token_to_req"],
            prefill,
            t["out"],
            output_gate=t["gate"],
            positions=t["positions"],
            compress_ratio=COMPRESS,
        )

    return go


# --------------------------------------------------------------------------- timing
def _graph_of(fn, reps):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return g.replay


def bench_many(fns, iters=20, reps=1, graph=True, flush_buf=None):
    """Interleaved timing: every fn is replayed once per outer iteration."""
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    calls = []
    for fn in fns:
        if graph:
            calls.append(_graph_of(fn, reps))
        else:
            def call(fn=fn):
                for _ in range(reps):
                    fn()

            calls.append(call)
    evs = [
        [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
         for _ in range(iters)]
        for _ in fns
    ]
    for i in range(iters):
        for j, call in enumerate(calls):
            if flush_buf is not None:
                flush_buf.fill_(0)
            evs[j][i][0].record()
            call()
            evs[j][i][1].record()
    torch.cuda.synchronize()
    out = []
    for j in range(len(fns)):
        ms = [s.elapsed_time(e) / reps for s, e in evs[j]]
        out.append(
            {
                "med_ms": statistics.median(ms),
                "min_ms": min(ms),
                "mean_ms": statistics.fmean(ms),
            }
        )
    return out


# --------------------------------------------------------------------------- numerics
def torch_ref(t: dict, n_rows: int = 8):
    """Exact fp32 reference for the first n_rows rows of the selection."""
    outs = []
    k_cache, v_cache = t["k_cache"], t["v_cache"]
    bt = t["block_table"]
    for r in range(n_rows):
        seq_len = int(t["positions"][r]) + 1
        vis = seq_len // COMPRESS
        expanded = min(vis, BLOCK_TOPK)
        blk = t["indices"][r, :expanded].long()
        tok = (blk[:, None] * COMPRESS + torch.arange(COMPRESS, device=DEV)[None, :]).reshape(-1)
        tail_start = vis * COMPRESS
        tail_n = seq_len - tail_start
        if tail_n:
            tok = torch.cat([tok, tail_start + torch.arange(tail_n, device=DEV)])
        page = tok // PAGE
        off = tok % PAGE
        phys = bt[0, page].long()
        kk = k_cache[phys, off, 0].float()
        vv = v_cache[phys, off, 0].float()
        scores = (t["q"][r].float() @ kk.T) * SCALE
        p = torch.softmax(scores, dim=-1)
        acc = p @ vv
        o = acc.to(torch.bfloat16).float() * torch.sigmoid(t["gate"][r].float())
        outs.append(o.to(torch.bfloat16))
    return torch.stack(outs)


def cmp(a: torch.Tensor, b: torch.Tensor):
    a = a.float()
    b = b.float()
    d = (a - b).abs()
    denom = b.abs().clamp_min(1e-3)
    return {
        "max_abs": float(d.max()),
        "max_rel": float((d / denom).max()),
        "n_diff": int((d > 0).sum()),
        "n": a.numel(),
    }


# --------------------------------------------------------------------------- driver
def shape_name(rows, ctx):
    return f"{rows}@{ctx // 1024}K"


def run_shape(rows, ctx, configs, prefill, iters, reps, flush_buf, check_ref, pattern="random"):
    t = build(rows, ctx, pattern=pattern)
    res = {"rows": rows, "ctx": ctx, "configs": {}}
    ref = torch_ref(t, min(8, rows)) if check_ref else None
    stock = stock_knobs(t, prefill)
    stock_full, _sk, _sm, stock_splits = make_launch(t, *stock)
    stock_full()
    torch.cuda.synchronize()
    stock_out = t["out"].clone()
    res["auto"] = list(stock)
    wrap = wrapper_fn(t, prefill)
    res["wrapper_ms"] = bench_many([wrap], iters=max(5, iters // 2), graph=False)[0]["med_ms"]
    t["out"].zero_()
    stock_full()
    torch.cuda.synchronize()
    res["launcher_matches_wrapper"] = bool(torch.equal(t["out"], stock_out))
    if check_ref:
        res["ref_diff_stock"] = cmp(stock_out[: len(ref)], ref)

    entries = []
    for spec in configs:
        if spec == "auto":
            knobs = stock
        else:
            parts = [int(x) for x in spec.split("/")]
            parts += list((1, 2, 2)[len(parts) - 2 :])  # splits, stages, merge warps
            knobs = tuple(parts[:5])
        full, kern, merger, splits = make_launch(t, *knobs)
        t["out"].zero_()
        full()
        torch.cuda.synchronize()
        got = t["out"].clone()
        rec = {
            "knobs": list(knobs),
            "splits": splits,
            "diff_vs_stock": cmp(got, stock_out),
        }
        if check_ref:
            rec["diff_vs_ref"] = cmp(got[: len(ref)], ref)
        entries.append({"spec": spec, "rec": rec, "full": full, "kern": kern, "merge": merger})
        res["configs"][spec] = rec
    if check_ref:
        del ref
    del stock_out

    timing = bench_many([e["full"] for e in entries], iters, reps, True, flush_buf)
    for e, tm in zip(entries, timing):
        e["rec"]["full"] = tm
    timing = bench_many([e["kern"] for e in entries], iters, reps, True, flush_buf)
    for e, tm in zip(entries, timing):
        e["rec"]["kernel"] = tm
    ms = [e for e in entries if e["merge"] is not None]
    if ms:
        timing = bench_many([e["merge"] for e in ms], iters, reps, True, flush_buf)
        for e, tm in zip(ms, timing):
            e["rec"]["merge"] = tm

    order = sorted(entries, key=lambda e: e["rec"]["full"]["med_ms"])
    base = res["configs"]["auto"]["full"]["med_ms"] if "auto" in res["configs"] else order[0]["rec"]["full"]["med_ms"]
    for e in order:
        r = e["rec"]
        k = r["knobs"]
        r["speedup_vs_auto"] = base / r["full"]["med_ms"]
        print(
            f"  {shape_name(rows, ctx):>10} {e['spec']:>14} bn={k[0]:>2} w={k[1]} "
            f"sp={r['splits']:>2} st={k[3]} mw={k[4]}  full={r['full']['med_ms']*1e3:7.1f}us "
            f"(min {r['full']['min_ms']*1e3:7.1f}) kern={r['kernel']['med_ms']*1e3:7.1f}us "
            f"merge={r.get('merge', {}).get('med_ms', 0)*1e3:5.1f}us "
            f"x{base / r['full']['med_ms']:.3f} maxabs={r['diff_vs_stock']['max_abs']:.3g}",
            flush=True,
        )
    del t, stock_full
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="prefill")
    ap.add_argument("--rows", default="1088,2048,4096")
    ap.add_argument("--ctx", default="16384")
    ap.add_argument("--configs", default="auto")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--flush", type=int, default=0)
    ap.add_argument("--check-ref", type=int, default=1)
    ap.add_argument("--pattern", default="random", choices=("random", "window"))
    ap.add_argument("--lock", type=int, default=0, help="flock /tmp/qwen4-gpu.lock first")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.lock:
        try:
            fh = open("/tmp/qwen4-gpu.lock", "r")
        except FileNotFoundError:
            fh = open("/tmp/qwen4-gpu.lock", "w")
        fcntl.flock(fh, fcntl.LOCK_EX)
        print("lock acquired", flush=True)

    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    print(f"device {name} cap {cap}  WIDTH={WIDTH} TABLE_WIDTH={TABLE_WIDTH}", flush=True)
    assert cap == (8, 6), cap
    flush_buf = torch.empty(32 << 20, dtype=torch.int8, device=DEV) if args.flush else None
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    rows_list = [int(x) for x in args.rows.split(",")]
    prefill = args.mode != "decode"
    ctx_list = [int(c) for c in args.ctx.split(",")]
    results = []
    for ctx in ctx_list:
        for rows in rows_list:
            t0 = time.time()
            r = run_shape(
                rows, ctx, configs, prefill, args.iters, args.reps, flush_buf,
                bool(args.check_ref), args.pattern,
            )
            r["wall_s"] = round(time.time() - t0, 1)
            results.append(r)
            print(f"[{shape_name(rows, ctx)}] wall {r['wall_s']}s", flush=True)
    payload = {
        "device": name,
        "cap": list(cap),
        "rows_list": rows_list,
        "ctx_list": ctx_list,
        "prefill_config": prefill,
        "iters": args.iters,
        "reps": args.reps,
        "flush": args.flush,
        "pattern": args.pattern,
        "results": results,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=1)
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
