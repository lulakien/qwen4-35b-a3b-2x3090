#!/usr/bin/env python3
"""Repeat the *same* short prompt N times (fresh cache_salt each time) and
report, per position, how much the teacher-forced logprob moves.

  python3 aa_short.py [--reps 8] [--lens 1,2,8,64,256]

A length sweep localises the nondeterminism: if a 1-token prompt already
varies, it is in the per-token forward (embedding/PLE/MoE/GEMM); if only
multi-token prompts vary, it needs attention or the chunked prefill.
"""

import argparse
import json
import sys
import uuid

BENCH = "/home/eren/ai/qwen4-35b-3090/bench"
sys.path.insert(0, BENCH)
import common as C  # noqa: E402

TEXT = (
    "The quick brown fox jumps over the lazy dog while the engineer reads a "
    "long log file and wonders why the numbers keep changing between runs. "
    "Every kernel on the path was measured twenty times on identical inputs "
    "and every one of them came back bitwise identical, which is why this "
    "result is so surprising to the whole team on a quiet Friday afternoon. "
)


def one_logprob(ids, salt):
    body = {"model": C.MODEL, "prompt": ids, "max_tokens": 1,
            "temperature": 0, "prompt_logprobs": 1, "cache_salt": salt}
    r = C.post_json("/v1/completions", body)
    plp = r["choices"][0]["prompt_logprobs"]
    out = []
    for pos, d in enumerate(plp):
        if not d:
            out.append(None)
            continue
        v = d.get(str(ids[pos])) if pos < len(ids) else None
        out.append(None if v is None else v["logprob"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--lens", default="1,2,8,64,256")
    a = ap.parse_args()

    full = C.tokenize(TEXT)
    print("tokenized len", len(full), flush=True)
    res = {}
    for n in [int(x) for x in a.lens.split(",")]:
        ids = full[:n]
        runs = [one_logprob(ids, f"short-{uuid.uuid4().hex}") for _ in range(a.reps)]
        # per-position spread over the reps (max - min), skipping the first slot
        cols = []
        for p in range(1, len(ids)):
            vals = [r[p] for r in runs if r[p] is not None]
            if len(vals) >= 2:
                cols.append((p, max(vals) - min(vals), vals[0]))
        spread = [c[1] for c in cols]
        res[n] = {"spread": spread, "vals_first": [c[2] for c in cols]}
        print(f"prompt_len {n:4d}: n_pos {len(spread):3d} "
              f"max_spread {max(spread) if spread else 0:.6f}  "
              f"mean_spread {sum(spread)/max(1,len(spread)):.6f}  "
              f"exact_positions {sum(1 for s in spread if s == 0)}/{len(spread)}",
              flush=True)
    json.dump(res, open("results/aa_probe/short_sweep.json", "w"))


if __name__ == "__main__":
    main()
