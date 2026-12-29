#!/usr/bin/env python3
"""How much context can several chats keep cached before they evict each other? N chats grow in turn by a fixed step; every turn
should hit the cache up to the chat's previous length. Past the real capacity whole chats are recomputed (the reported pool size
overstates it: recurrent-state checkpoints and the drafter's cache share the memory). Deterministic, needs an idle server.
usage: cache_capacity.py [--chats 4] [--start 90000] [--step 2500] [--max 135000] [--answer 64] [--out F.json]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--chats", type=int, default=4); ap.add_argument("--start", type=int, default=90000)
ap.add_argument("--step", type=int, default=2500); ap.add_argument("--max", type=int, default=135000)
ap.add_argument("--answer", type=int, default=64); ap.add_argument("--out", default=""); a = ap.parse_args()
G = C.nonce("cap")
ids = []
for i in range(a.chats):
    text = C.repo_corpus(seed=300 + i, min_bytes=a.max * 6)
    ids.append(C.post_json("/tokenize", {"model": C.MODEL, "prompt": text, "add_special_tokens": False})["tokens"])
    assert len(ids[-1]) >= a.max, len(ids[-1])


def turn(i, n):
    t = time.time()
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": ids[i][:n], "max_tokens": a.answer, "temperature": 0,
                                        "ignore_eos": True, "cache_salt": f"{G}{i}"})
    return ((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0), time.time() - t


for i in range(a.chats):
    turn(i, a.start)
n, rows, bad = a.start, [], 0
while n + a.step <= a.max and bad < 2:
    prev, n = n, n + a.step
    got = [turn(i, n) for i in range(a.chats)]
    miss = sum(c < prev - 5000 for c, _ in got)
    rows.append({"ctx": n, "total": n * a.chats, "missed": miss, "cached": [c for c, _ in got], "s": [round(s, 2) for _, s in got]})
    bad = bad + 1 if miss else 0
    if miss:
        print(rows[-1], flush=True)
ok = [r["total"] for r in rows if not r["missed"]]
print(f"largest total context with every chat still cached: {max(ok) if ok else 0} tokens ({a.chats} chats)")
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)
