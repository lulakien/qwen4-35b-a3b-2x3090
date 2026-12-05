#!/usr/bin/env python3
"""Turn tap dumps (tools/drafter/dump_taps.py) into SpecForge offline DFlash/DFlash2 feature files.

Input:  <taps>/<key>.safetensors  input_ids int32 [N], hidden_states bf16 [N, 5*2048], metadata prompt_len, ...
Output: <out>/<key>.ckpt          torch.save({"input_ids": int64 [N], "loss_mask": int64 [N],
                                              "hidden_states": bf16 [N, 10240]})

This is the record SpecForge's offline reader loads (specforge/runtime/data_plane/offline_reader.py, keys of the
"dflash2" protocol: input_ids, hidden_states, loss_mask; scripts/prepare_hidden_states.py writes the same keys
as aux_hidden_state, an accepted alias). Rows are unshifted: hidden_states[t] is the target's tap for input token
t, as at serving time. The trainer never sees the target model; it reads embed_tokens + lm_head from
model.target_model_path.

loss_mask = 1 exactly on the target-generated response tokens (positions prompt_len .. N-1; the prompt,
including earlier dataset-written assistant turns of multi-turn prompts and tool results, is 0). DFlash anchors
need two consecutive supervised tokens, so every block starts on a response token, like at serving time where
the anchor is always a token the target just emitted.

Checks per sample: shapes, dtype bf16, finite values, prompt_len < N, --min-supervised response tokens.
--delete-src removes each dump after its .ckpt is written (keeps peak disk at one copy of the round).

usage: build_dataset.py --taps DIR [--taps DIR ...] --out DIR [--max-len 8192] [--delete-src]
                        [--min-supervised 16] [--hidden 10240] [--check-finite]
"""
import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open


def convert(src, dst, *, max_len, hidden_width, min_supervised, check_finite):
    with safe_open(src, framework="pt") as f:
        meta = f.metadata() or {}
        ids = f.get_tensor("input_ids")
        hidden = f.get_tensor("hidden_states")
    n = int(ids.shape[0])
    prompt_len = int(meta["prompt_len"])
    if hidden.dim() != 2 or hidden.shape[0] != n or hidden.shape[1] != hidden_width:
        raise ValueError(f"hidden_states {tuple(hidden.shape)} vs input_ids [{n}] / width {hidden_width}")
    if hidden.dtype != torch.bfloat16:
        raise ValueError(f"hidden_states dtype {hidden.dtype}, expected bfloat16")
    if check_finite and not bool(torch.isfinite(hidden).all()):
        raise ValueError("non-finite hidden state values")
    n = min(n, max_len)
    if not 0 < prompt_len < n:
        raise ValueError(f"prompt_len {prompt_len} outside (0, {n})")
    if n - prompt_len < min_supervised:
        raise ValueError(f"only {n - prompt_len} supervised tokens (< {min_supervised})")
    loss_mask = torch.zeros(n, dtype=torch.long)
    loss_mask[prompt_len:] = 1
    record = {"input_ids": ids[:n].to(torch.long).contiguous(), "loss_mask": loss_mask,
              "hidden_states": hidden[:n].contiguous()}
    tmp = os.path.join(os.path.dirname(dst), "." + os.path.basename(dst) + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(record, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)
    return {"n_tokens": n, "supervised": n - prompt_len, "domain": meta.get("domain"),
            "thinking": meta.get("thinking"), "tap_mode": meta.get("tap_mode"), "layers": meta.get("layers")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taps", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--hidden", type=int, default=5 * 2048)
    ap.add_argument("--min-supervised", type=int, default=16)
    ap.add_argument("--check-finite", action="store_true", help="scan every value (slower)")
    ap.add_argument("--delete-src", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(os.path.join(d, f) for d in a.taps for f in os.listdir(d)
                   if f.endswith(".safetensors") and not f.startswith("."))
    stats = {"ok": 0, "skip_exists": 0, "bad": 0, "tokens": 0, "supervised": 0, "by_domain": {}, "tap_modes": {}}
    t0 = time.time()
    for i, src in enumerate(files):
        dst = os.path.join(a.out, os.path.basename(src)[: -len(".safetensors")] + ".ckpt")
        if os.path.exists(dst):
            stats["skip_exists"] += 1
            if a.delete_src:
                os.unlink(src)
            continue
        try:
            info = convert(src, dst, max_len=a.max_len, hidden_width=a.hidden, min_supervised=a.min_supervised,
                           check_finite=a.check_finite)
        except Exception as e:  # noqa: BLE001
            stats["bad"] += 1
            print(f"skip {src}: {e}", file=sys.stderr)
            continue
        stats["ok"] += 1
        stats["tokens"] += info["n_tokens"]
        stats["supervised"] += info["supervised"]
        d = stats["by_domain"].setdefault(str(info["domain"]), {"n": 0, "tokens": 0, "supervised": 0})
        d["n"] += 1
        d["tokens"] += info["n_tokens"]
        d["supervised"] += info["supervised"]
        stats["tap_modes"][str(info["tap_mode"])] = stats["tap_modes"].get(str(info["tap_mode"]), 0) + 1
        if a.delete_src:
            os.unlink(src)
        if (i + 1) % 200 == 0:
            print(f"[{i + 1}/{len(files)}] {stats['tokens']} tok, {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "dataset_meta.json"), "w") as fh:
        json.dump(dict(stats, sources=a.taps, max_len=a.max_len), fh, indent=1)
    print(json.dumps(stats))
    if len(stats["tap_modes"]) > 1:
        print("WARNING: mixed tap modes in one dataset", file=sys.stderr)
    return 1 if stats["bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
