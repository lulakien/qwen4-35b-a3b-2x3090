#!/usr/bin/env python3
"""qsa86 split-K prefill vs the qsamr multi-row kernel on one sm_86 rank.

Run in the pinned image with qsamr/qsa.py mounted over ops/qsa.py (see
dev/run.sh or notes/qsamr.md):

  dev/run.sh /k/bench_qsamr.py --rows 1088,4096,7616 --ctx 16384,65536 \
      --configs 16/32/8/1/4,8/64/4/1/4 --out /k/out/bench.json
  dev/run.sh /k/bench_qsamr.py --dump '/k/capture/dumps/*.pt'

`--ctx dense` puts the chunk at positions 0..rows-1 (first chunk of a cold
prefill: rows below position 2048 select their full causal prefix). Timing is
CUDA-graph replay, interleaved (one replay of every variant per iteration),
median of --iters; --flush 1 writes 32 MB between replays (cold L2).
mr config spec: block_rows/block_n/num_warps/num_stages/num_dv[/fallback_pct].
"""

import argparse
import glob
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_qsamr as C  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q  # noqa: E402


def graph_of(fn, reps=1):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return g


def bench(fns, iters, flush):
    graphs = [graph_of(f) for f in fns]
    buf = torch.empty(32 << 20, dtype=torch.int8, device=C.DEV) if flush else None
    ev = [[(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(iters)] for _ in fns]
    for g in graphs:
        g.replay()
    for i in range(iters):
        for j, g in enumerate(graphs):
            if buf is not None:
                buf.fill_(0)
            ev[j][i][0].record()
            g.replay()
            ev[j][i][1].record()
    torch.cuda.synchronize()
    return [statistics.median(s.elapsed_time(e) for s, e in ev[j]) for j in range(len(fns))]


def prep_only(t, params):
    """Just the union prep kernel (for the time split); also returns counts."""
    p = C.mr_params(params)
    box = {}

    def go():
        box["meta"], box["counts"] = Q._qsamr_prepare(
            t["indices"], t["positions"], t["token_to_req"], t["block_table"],
            t["k_cache"], C.COMPRESS, p.block_rows, p.fallback_pct)

    go()
    torch.cuda.synchronize()
    return go, box["counts"].clone()


def parse_cfg(s):
    return s


def run_case(t, label, cfgs, args):
    rows = t["q"].shape[0]
    res = {"case": label, "rows": rows, "ctx": t["ctx"]}
    pos = t["positions"]
    seq = (pos + 1).clamp_min(0)
    vis = seq // C.COMPRESS
    sel_tokens = (vis.clamp_max(C.BLOCK_TOPK) * C.COMPRESS + seq - vis * C.COMPRESS).float()
    res["sel_tokens_mean"] = float(sel_tokens.mean())
    fns = [lambda: C.run_stock(t)]
    names = ["qsa86"]
    ok_cfgs = []
    for c in cfgs:
        try:
            C.run_mr(t, c)
            ok_cfgs.append(c)
        except Exception as ex:  # e.g. OutOfResources (shared memory)
            print("skip", c, type(ex).__name__, str(ex)[:80], flush=True)
    cfgs = ok_cfgs
    for c in cfgs:
        fns.append(lambda c=c: C.run_mr(t, c))
        names.append("mr" + c)
        go, counts = prep_only(t, c)
        p = C.mr_params(c)
        # Executed (row, column) pairs over useful ones (the rows' own
        # selection sizes): every block runs its union x block_rows.
        # Fallback blocks (count -1) run split-K over their own selections.
        nb = counts.numel()
        sel_blk = torch.zeros(nb * p.block_rows, dtype=torch.float64, device=C.DEV)
        sel_blk[: sel_tokens.numel()] = sel_tokens.double()
        sel_blk = sel_blk.view(nb, p.block_rows).sum(1)
        fb = counts < 0
        pairs = torch.where(fb, sel_blk, counts.double() * C.COMPRESS * p.block_rows)
        res["union_over_sel_" + names[-1]] = float(pairs.sum() / sel_tokens.sum())
        res["fallback_frac_" + names[-1]] = float(fb.double().mean())
        fns.append(go)
        names.append("prep" + c.split("/")[0])
    # equality / sanity vs stock
    C.run_stock(t)
    torch.cuda.synchronize()
    stock = t["out"].clone()
    for c, n in zip(cfgs, [x for x in names if x.startswith("mr")]):
        C.run_mr(t, c)
        torch.cuda.synchronize()
        d = (t["out"].float() - stock.float()).abs()
        res["maxdiff_vs_qsa86_" + n] = float(d.max())
    times = bench(fns, args.iters, args.flush)
    res["ms"] = dict(zip(names, times))
    base = times[0]
    line = f"{label:>22} rows={rows:5d} sel={res['sel_tokens_mean']:6.0f}  qsa86 {base:7.3f} ms"
    for n, tm in zip(names[1:], times[1:]):
        if n.startswith("mr"):
            u = res["union_over_sel_" + n]
            f = res["fallback_frac_" + n]
            line += f" | {n} {tm:7.3f} ms x{base / tm:4.2f} (U/sel {u:4.2f} fb {f:.2f})"
        else:
            line += f" [{n} {tm:6.3f}]"
    print(line, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1088,4096,7616")
    ap.add_argument("--ctx", default="dense,16384,65536")
    ap.add_argument("--configs", default="16/32/8/1/4")
    ap.add_argument("--sel", default="synth", choices=("synth", "random"))
    ap.add_argument("--rho", type=float, default=0.97)
    ap.add_argument("--local", type=float, default=2.0)
    ap.add_argument("--dump", default="")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--flush", type=int, default=0)
    ap.add_argument("--stats", type=int, default=0, help="print overlap stats per case")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert torch.cuda.get_device_capability() == (8, 6)
    cfgs = [parse_cfg(s) for s in args.configs.split(",") if s]
    results = []
    if args.dump:
        for p in sorted(glob.glob(args.dump)):
            for rows in [int(x) for x in args.rows.split(",")] if args.rows != "all" else [None]:
                t = C.load_dump(p, rows)
                if args.stats:
                    print(p, C.overlap_stats(t["indices"], t["positions"]), flush=True)
                results.append(run_case(t, t["name"][:22], cfgs, args))
                del t
                torch.cuda.empty_cache()
    else:
        for ctx_s in args.ctx.split(","):
            for rows in [int(x) for x in args.rows.split(",")]:
                ctx = rows if ctx_s == "dense" else int(ctx_s)
                t = C.build(rows, ctx, sel=args.sel, rho=args.rho, local=args.local)
                if args.stats:
                    print(C.overlap_stats(t["indices"], t["positions"]), flush=True)
                results.append(run_case(t, f"{args.sel}@{ctx_s}", cfgs, args))
                del t
                torch.cuda.empty_cache()
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
