#!/usr/bin/env python3
"""Split speculative-decoding steps of a vLLM torch-profiler trace (rank 0) into phases, on the GPU timeline.

Per step (between consecutive `_expand_idx_mapping_kernel` launches = input preparation of the next step):
  prep      step start -> first `vocab_parallel_embedding` kernel (input/metadata kernels)
  verify    target forward over the k+1 tokens: first embedding kernel -> first sampler kernel
  sample    rejection sampling + state bookkeeping: first sampler kernel -> end of `postprocess_mamba_fused_kernel`
  draft     drafter (MTP passes or the DFlash2 block pass incl. its lm_head/argmax): -> next step start
Reports medians of wall time (GPU timeline incl. gaps) and of GPU-busy kernel time per phase, in ms.
usage: spec_step_split.py TRACE.json.gz [--skip N]
"""
import argparse
import collections
import gzip
import json
import statistics

SAMPLER = ("_gather_draft_sampled_kernel", "_bias_kernel", "_compute_local_logits_stats_kernel", "_rejection_kernel")
STEP = "_expand_idx_mapping_kernel"


def busy(kernels) -> float:
    """Union of kernel intervals (µs): overlapping kernels on different streams count once."""
    tot, cur_end = 0.0, None
    for k in kernels:
        b, e = k["ts"], k["ts"] + k["dur"]
        if cur_end is None or b >= cur_end:
            tot += e - b
            cur_end = e
        elif e > cur_end:
            tot += e - cur_end
            cur_end = e
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--skip", type=int, default=2, help="drop the first N steps (prefill / warm-up)")
    a = ap.parse_args()
    t = json.load(gzip.open(a.trace))
    # CUDA-graph replays and eager segments run on different streams: merge all kernels into one timeline.
    ks = sorted((e for e in t["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"), key=lambda e: e["ts"])
    starts = [i for i, k in enumerate(ks) if k["name"].startswith(STEP)]
    rows = []
    for s, e in zip(starts, starts[1:]):
        seg = ks[s:e]
        names = [k["name"] for k in seg]
        try:
            iemb = next(i for i, n in enumerate(names) if "vocab_parallel_embedding" in n)
            isam = next(i for i, n in enumerate(names) if i > iemb and n.startswith(SAMPLER))
            ipost = next(i for i, n in enumerate(names) if i > isam and n.startswith("postprocess_mamba_fused_kernel"))
        except StopIteration:
            continue
        t0, tend = seg[0]["ts"], ks[e]["ts"]
        bounds = {"prep": (0, iemb), "verify": (iemb, isam), "sample": (isam, ipost + 1), "draft": (ipost + 1, len(seg))}
        row = {}
        for ph, (i, j) in bounds.items():
            beg = seg[i]["ts"] if i < len(seg) else tend
            end = seg[j]["ts"] if j < len(seg) else tend
            row[ph + "_wall"] = (end - beg) / 1e3
            row[ph + "_busy"] = busy(seg[i:j]) / 1e3
        row["step_wall"] = (tend - t0) / 1e3
        rows.append(row)
    rows = rows[a.skip:]
    if not rows:
        raise SystemExit("no speculative steps found")
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    print(f"steps {len(rows)}  step wall median {med['step_wall']:.2f} ms")
    print("| phase | wall ms (median) | GPU-busy ms (median) |")
    print("|---|---|---|")
    for ph in ("prep", "verify", "sample", "draft"):
        print(f"| {ph} | {med[ph + '_wall']:.2f} | {med[ph + '_busy']:.2f} |")


if __name__ == "__main__":
    main()
