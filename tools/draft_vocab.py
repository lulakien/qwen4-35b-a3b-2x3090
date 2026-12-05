#!/usr/bin/env python3
"""Build the draft-vocabulary order for the `draftw8` [draft-vocab] option: token ids by frequency in
assistant-style text (chat answers, code answers, Turkish Wikipedia), most frequent first, plus a coverage
report on held-out text. Runs on CPU inside the pinned image (it has transformers and pyarrow):

  docker run --rm -v ~/ai/models/qwen4-35b-a3b-w4a16-fp8ple:/m:ro -v ~/ai/data/vocabfreq:/d:ro \\
    -v $PWD:/w --entrypoint python3 $IMAGE /w/tools/draft_vocab.py --model /m --data /d \\
    --out /w/patches/draftw8/draft_vocab_order.npy

The order covers every token seen; unseen tokens follow in id order. Added/special tokens are reported
separately (the server adds them to every draft vocab via QWEN4_DRAFT_VOCAB_EXTRA)."""
import argparse
import glob
import os
import random

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def texts(data, which, limit):
    out = []
    if which == "prose":
        for f in sorted(glob.glob(f"{data}/ultrachat/**/*.parquet", recursive=True)):
            for msgs in pq.read_table(f, columns=["messages"]).column("messages").to_pylist():
                out += [m["content"] for m in msgs if m["role"] == "assistant"]
                if len(out) >= limit:
                    return out
    elif which == "code":
        for f in sorted(glob.glob(f"{data}/codefeedback/**/*.jsonl", recursive=True)
                        + glob.glob(f"{data}/codefeedback/**/*.parquet", recursive=True)):
            if f.endswith(".parquet"):
                rows = pq.read_table(f).to_pylist()
            else:
                import json
                rows = [json.loads(line) for line in open(f)]
            for r in rows:
                a = r.get("answer") or r.get("output") or ""
                if a:
                    out.append(a)
                if len(out) >= limit:
                    return out
    elif which == "tr":
        for f in sorted(glob.glob(f"{data}/wiki_tr/**/*.parquet", recursive=True)):
            for t in pq.read_table(f, columns=["text"]).column("text").to_pylist():
                out.append(t[:4000])
                if len(out) >= limit:
                    return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=60000, help="documents per domain")
    ap.add_argument("--weights", default="prose=0.45,code=0.40,tr=0.15")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    vocab = len(tok)
    weights = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    freq = np.zeros(vocab + 1024, dtype=np.float64)
    held = {}
    for dom, w in weights.items():
        docs = texts(a.data, dom, a.limit)
        if not docs:
            print(f"{dom}: no data, skipped")
            continue
        random.Random(0).shuffle(docs)
        cut = max(1, len(docs) // 20)
        held[dom], train = docs[:cut], docs[cut:]
        c = np.zeros_like(freq)
        n = 0
        for i in range(0, len(train), 512):
            for ids in tok(train[i:i + 512], add_special_tokens=False)["input_ids"]:
                np.add.at(c, ids, 1)
                n += len(ids)
        print(f"{dom}: {len(train)} docs, {n} tokens, {int((c > 0).sum())} distinct")
        freq += w * c / max(n, 1)
    seen = np.flatnonzero(freq > 0)
    order = seen[np.argsort(-freq[seen], kind="stable")]
    rest = np.setdiff1d(np.arange(vocab), order)
    order = np.concatenate([order, rest]).astype(np.int32)
    np.save(a.out, order[:131072])
    special = sorted(tok.added_tokens_decoder.keys())
    print(f"vocab {vocab}; added/special tokens: {len(special)} (ids {special[:3]}..{special[-3:]})")
    with open(os.path.splitext(a.out)[0] + "_special.txt", "w") as f:
        f.write(",".join(str(t) for t in special) + "\n")
    print("\nheld-out coverage (fraction of tokens inside the top-K set):")
    ks = [8192, 16384, 24576, 32768, 49152, 65536, 98304]
    print("| domain | " + " | ".join(f"K={k // 1024}K" for k in ks) + " |")
    print("|---" * (len(ks) + 1) + "|")
    rank = np.full(vocab + 1024, 1 << 30, dtype=np.int64)
    rank[order] = np.arange(len(order))
    for dom, docs in held.items():
        ids = np.concatenate([np.asarray(x, dtype=np.int64)
                              for x in tok(docs, add_special_tokens=False)["input_ids"] if x])
        r = rank[ids]
        print(f"| {dom} ({len(ids)} tok) | " + " | ".join(f"{(r < k).mean() * 100:.2f}%" for k in ks) + " |")


if __name__ == "__main__":
    main()
