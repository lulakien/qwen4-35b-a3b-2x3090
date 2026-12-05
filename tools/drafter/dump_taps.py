#!/usr/bin/env python3
"""Capture the DFlash2 target taps for generated samples: prefill-only requests to a server that runs the
tapdump overlay (patches/tapdump, started by tools/drafter/serve_tapdump.sh).

For every record of gen_data.py's jsonl it prefills prompt_token_ids + completion_token_ids (truncated to
--max-len) through /v1/completions with max_tokens 1 and a unique cache_salt (no prefix-cache hits, so every
position is computed). The overlay writes each prefill segment's taps to <dump-dir>/chunks; this script assigns
segments to its in-flight requests by (start position, token ids), checks that positions 0..N-1 are covered
exactly once, and writes one file per sample to --out:

  <out>/<key>.safetensors   input_ids int32 [N], hidden_states bf16 [N, 5*2048] (taps concatenated in layer
                            order 19,23,27,31,35 = the drafter's fc input), metadata: key, id, source, domain,
                            thinking, prompt_len, n_tokens, truncated, layers, tap_mode
  <out>/index.jsonl         one line per sample written

Resumable (existing outputs are skipped). <dump-dir>/ARMED exists only while this script runs; chunks it cannot
assign (warmup/dummy runs, other traffic) are deleted and counted. Run it with the trainer venv's Python
(needs torch + safetensors): ~/ai/drafter-env/.venv/bin/python tools/drafter/dump_taps.py ...

usage: dump_taps.py --gen GEN.jsonl [--gen ...] --out DIR [--dump-dir ~/ai/data/drafter/tapdump]
                    [--max-len 8192] [--concurrency 2] [--limit N] [--domains ...] [--base URL]
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE = os.environ.get("BASE", "http://127.0.0.1:8020").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b-w4a16")
EXPECTED_LAYERS = [19, 23, 27, 31, 35]


def post(base, path, payload, timeout):
    req = urllib.request.Request(base + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"POST {path} -> HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from None


def safe_name(key):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


class Req:
    def __init__(self, rec, ids, max_len):
        self.rec = rec
        self.key = rec["key"]
        self.ids = torch.tensor(ids, dtype=torch.int32)
        self.n = len(ids)
        self.covered = 0
        self.parts = []
        self.layers = None
        self.tap_mode = None
        self.future = None
        self.http_done_at = None
        self.truncated = len(rec["prompt_token_ids"]) + len(rec["completion_token_ids"]) > max_len


def load_chunk(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        layers = json.loads(meta.get("layers", "[]"))
        ids = f.get_tensor("input_ids")
        pos = f.get_tensor("positions")
        taps = [f.get_tensor(f"tap_{layer}") for layer in layers]
    return ids, pos, layers, meta.get("tap_mode"), taps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", action="append", required=True, help="gen_data.py output (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-dir", default=os.path.expanduser("~/ai/data/drafter/tapdump"),
                    help="host side of the directory mounted as QWEN4_TAP_DUMP_DIR in the container")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--min-completion", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--domains", default="chat,code,agent")
    ap.add_argument("--chunk-timeout", type=float, default=120.0,
                    help="seconds to wait for a sample's chunks after its HTTP response")
    ap.add_argument("--first-timeout", type=float, default=60.0,
                    help="abort if the first sample produces no chunk at all (overlay not active)")
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()

    domains = set(a.domains.split(","))
    os.makedirs(a.out, exist_ok=True)
    done = {f[: -len(".safetensors")] for f in os.listdir(a.out) if f.endswith(".safetensors")}
    todo = []
    for path in a.gen:
        with open(path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("domain") not in domains or safe_name(rec["key"]) in done:
                    continue
                if len(rec.get("completion_token_ids") or []) < a.min_completion:
                    continue
                todo.append(rec)
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} samples already in {a.out}; {len(todo)} to capture", flush=True)
    if not todo:
        return 0

    chunks = os.path.join(a.dump_dir, "chunks")
    os.makedirs(chunks, exist_ok=True)  # created by us (not the container's root) so we can delete its files
    stale = [f for f in os.listdir(chunks) if f.endswith(".safetensors")]
    for f in stale:
        os.unlink(os.path.join(chunks, f))
    if stale:
        print(f"removed {len(stale)} stale chunk files", flush=True)
    armed = os.path.join(a.dump_dir, "ARMED")
    open(armed, "w").close()

    index = open(os.path.join(a.out, "index.jsonl"), "a")
    stats = {"ok": 0, "fail": 0, "unmatched": 0, "tokens": 0, "t0": time.time(), "first_chunk": False}
    queue = iter(todo)
    inflight = []

    def send(req):
        body = {"model": a.model, "prompt": req.ids.tolist(), "max_tokens": 1, "temperature": 0.0,
                "cache_salt": uuid.uuid4().hex}
        return post(a.base, "/v1/completions", body, a.timeout)

    def finish(req, ok, why=""):
        inflight.remove(req)
        if not ok:
            stats["fail"] += 1
            print(f"FAIL {req.key}: {why}", file=sys.stderr, flush=True)
            return
        hidden = torch.cat([torch.cat(p, dim=-1) for p in req.parts], dim=0)
        assert hidden.shape[0] == req.n
        rec = req.rec
        meta = {"key": req.key, "id": str(rec.get("id")), "source": str(rec.get("source")),
                "domain": str(rec.get("domain")), "thinking": str(bool(rec.get("thinking"))),
                "prompt_len": str(min(len(rec["prompt_token_ids"]), req.n)), "n_tokens": str(req.n),
                "truncated": str(req.truncated), "layers": json.dumps(req.layers), "tap_mode": str(req.tap_mode),
                "finish_reason": str(rec.get("finish_reason"))}
        name = safe_name(req.key) + ".safetensors"
        tmp = os.path.join(a.out, "." + name + ".tmp")
        save_file({"input_ids": req.ids, "hidden_states": hidden.contiguous()}, tmp, metadata=meta)
        os.replace(tmp, os.path.join(a.out, name))
        index.write(json.dumps({"key": req.key, "file": name, "n_tokens": req.n,
                                "prompt_len": int(meta["prompt_len"]), "domain": rec.get("domain"),
                                "thinking": bool(rec.get("thinking")), "truncated": req.truncated}) + "\n")
        index.flush()
        stats["ok"] += 1
        stats["tokens"] += req.n
        n = stats["ok"] + stats["fail"]
        if n % 25 == 0:
            dt = time.time() - stats["t0"]
            print(f"[{n}/{len(todo)}] ok {stats['ok']} fail {stats['fail']} unmatched-chunks {stats['unmatched']} "
                  f"{stats['tokens']} tok ({stats['tokens'] / dt:.0f} tok/s)", flush=True)

    def assign(path):
        ids, pos, layers, tap_mode, taps = load_chunk(path)
        s, n = int(pos[0]), int(ids.shape[0])
        contiguous = bool((pos == torch.arange(s, s + n, dtype=pos.dtype)).all())
        for req in inflight:
            if contiguous and req.covered == s and s + n <= req.n and torch.equal(req.ids[s:s + n], ids):
                if req.layers is None:
                    req.layers, req.tap_mode = layers, tap_mode
                    if layers != EXPECTED_LAYERS:
                        print(f"warning: tap layers {layers} != {EXPECTED_LAYERS}", file=sys.stderr)
                if layers != req.layers:
                    return False
                req.parts.append(taps)
                req.covered += n
                return True
        return False

    ex = cf.ThreadPoolExecutor(a.concurrency)
    try:
        while True:
            while len(inflight) < a.concurrency:
                rec = next(queue, None)
                if rec is None:
                    break
                ids = (rec["prompt_token_ids"] + rec["completion_token_ids"])[: a.max_len]
                req = Req(rec, ids, a.max_len)
                inflight.append(req)  # registered before sending: its chunks can never arrive first
                req.future = ex.submit(send, req)
            if not inflight:
                break
            names = sorted(f for f in os.listdir(chunks) if f.endswith(".safetensors"))
            for f in names:
                p = os.path.join(chunks, f)
                try:
                    matched = assign(p)
                except Exception as e:  # noqa: BLE001  torn/foreign file
                    print(f"bad chunk {f}: {e!r}", file=sys.stderr)
                    matched = False
                if matched:
                    stats["first_chunk"] = True
                else:
                    stats["unmatched"] += 1
                os.unlink(p)
            now = time.time()
            for req in list(inflight):
                if req.future.done() and req.http_done_at is None:
                    req.http_done_at = now
                    err = req.future.exception()
                    if err is not None:
                        finish(req, False, f"http: {err!r}")
                        continue
                if req.covered == req.n:
                    if req.http_done_at is not None:
                        finish(req, True)
                elif req.http_done_at is not None and now - req.http_done_at > a.chunk_timeout:
                    finish(req, False, f"chunks cover {req.covered}/{req.n} positions after {a.chunk_timeout}s")
            answered = [r.http_done_at for r in inflight if r.http_done_at]
            if not stats["first_chunk"] and answered and now - min(answered) > a.first_timeout:
                raise SystemExit("no tap chunks arrived: is patches/tapdump LAST in OVERLAYS, QWEN4_TAP_DUMP_DIR set,"
                                 f" {a.dump_dir} mounted read-write at that path, and SPEC=dflash2? "
                                 "(tools/drafter/serve_tapdump.sh does all four)")
            time.sleep(0.02)
    finally:
        if os.path.exists(armed):
            os.unlink(armed)
        ex.shutdown(wait=False, cancel_futures=True)
        index.close()
    dt = time.time() - stats["t0"]
    print(json.dumps({"ok": stats["ok"], "fail": stats["fail"], "unmatched_chunks": stats["unmatched"],
                      "tokens": stats["tokens"], "wall_min": round(dt / 60, 1),
                      "tok_s": round(stats["tokens"] / max(dt, 1e-9))}), flush=True)
    return 1 if stats["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
