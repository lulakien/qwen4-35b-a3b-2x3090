#!/usr/bin/env python3
"""Regenerate drafter training responses with OUR target (self-distillation data, notes/drafter-training.md sec. 4).

Reads prompt records from tools/drafter/prep_prompts.py (train.jsonl / eval.jsonl), sends each to the server's
OpenAI chat API (greedy by default), and appends one JSON line per finished request to --out:

  {"key", "id", "source", "domain", "split", "thinking", "messages", "tools",
   "prompt_token_ids", "completion_token_ids",       # exact ids the target prefilled / generated
   "ids_mode",                                        # return_token_ids | logprobs (see below)
   "content", "reasoning_content", "tool_calls", "finish_reason", "usage", "gen": {...}, "elapsed_s"}

Token ids: requests set ``return_token_ids`` (vLLM extension); if the server does not return them, the script
switches to ``logprobs`` + ``return_tokens_as_token_ids`` for the completion and ``/tokenize`` (chat form) for the
prompt, and records that in ``ids_mode``. dump_taps.py prefills prompt_token_ids + completion_token_ids verbatim,
so the drafter trains on exactly the tokens the target produced (no re-tokenization).

Resumable: keys already in --out are skipped; failures go to <out>.errors.jsonl and are retried on the next run.
Thinking: --thinking record (per-prompt flag from prep_prompts.py, default) | on | off | both (each prompt twice).
Round sizing: --token-budget stops submitting once this run's prompt+completion tokens reach the budget
(one round = ~3.9M positions = ~80 GB of bf16 taps; see the runbook).

usage: gen_data.py --prompts ~/ai/data/drafter/prompts/train.jsonl --out ~/ai/data/drafter/gen/train.jsonl
                   [--concurrency 8] [--temperature 0] [--max-tokens 6144] [--thinking record]
                   [--domains chat,code,agent] [--limit N] [--token-budget N] [--skip-from EARLIER.jsonl ...]
                   [--base URL] [--model NAME]
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:8020").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b-w4a16")


def post(base, path, payload, timeout):
    req = urllib.request.Request(base + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:1000]
        raise RuntimeError(f"POST {path} -> HTTP {exc.code}: {detail}") from None


def key_of(rec, thinking):
    return f"{rec['id']}:{'think' if thinking else 'nothink'}"


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a torn last line from a killed run
    return done


class Generator:
    def __init__(self, a):
        self.a = a
        self.mode = "return_token_ids"  # downgraded to "logprobs" once if the server ignores return_token_ids
        self.mode_lock = threading.Lock()

    def body(self, rec, thinking, mode):
        a = self.a
        b = {"model": a.model, "messages": rec["messages"], "max_tokens": a.max_tokens,
             "temperature": a.temperature, "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
        if a.temperature > 0:
            b.update(top_p=a.top_p, top_k=a.top_k, seed=a.seed)
        if rec.get("tools"):
            b["tools"] = rec["tools"]
            b["tool_choice"] = "auto"
        if mode == "return_token_ids":
            b["return_token_ids"] = True
        else:
            b["logprobs"] = True
            b["return_tokens_as_token_ids"] = True
        return b

    def prompt_ids_via_tokenize(self, rec, thinking):
        b = {"model": self.a.model, "messages": rec["messages"], "add_generation_prompt": True,
             "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
        if rec.get("tools"):
            b["tools"] = rec["tools"]
        r = post(self.a.base, "/tokenize", b, self.a.timeout)
        return r["tokens"] if isinstance(r, dict) else r

    def run(self, rec, thinking):
        t0 = time.time()
        mode = self.mode
        r = post(self.a.base, "/v1/chat/completions", self.body(rec, thinking, mode), self.a.timeout)
        ch = (r.get("choices") or [{}])[0]
        prompt_ids, comp_ids = r.get("prompt_token_ids") or ch.get("prompt_token_ids"), ch.get("token_ids")
        if mode == "return_token_ids" and (prompt_ids is None or comp_ids is None):
            with self.mode_lock:
                if self.mode == "return_token_ids":
                    print("server did not return token ids; switching to logprobs + /tokenize", file=sys.stderr)
                    self.mode = "logprobs"
            return self.run(rec, thinking)
        if mode == "logprobs":
            lp = (ch.get("logprobs") or {}).get("content") or []
            if any(not str(x.get("token", "")).startswith("token_id:") for x in lp):
                raise RuntimeError("logprobs tokens are not 'token_id:N' (return_tokens_as_token_ids unsupported)")
            comp_ids = [int(x["token"].split(":", 1)[1]) for x in lp]
            prompt_ids = self.prompt_ids_via_tokenize(rec, thinking)
        msg = ch.get("message") or {}
        usage = r.get("usage") or {}
        if usage.get("completion_tokens") not in (None, len(comp_ids)):
            raise RuntimeError(f"completion ids {len(comp_ids)} != usage {usage.get('completion_tokens')}")
        return {"key": key_of(rec, thinking), "id": rec["id"], "source": rec.get("source"),
                "domain": rec.get("domain"), "split": rec.get("split"), "thinking": bool(thinking),
                "messages": rec["messages"], "tools": rec.get("tools"),
                "prompt_token_ids": [int(x) for x in prompt_ids], "completion_token_ids": [int(x) for x in comp_ids],
                "ids_mode": mode, "content": msg.get("content"),
                "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning"),
                "tool_calls": msg.get("tool_calls") or None, "finish_reason": ch.get("finish_reason"),
                "usage": usage, "gen": {"model": self.a.model, "temperature": self.a.temperature,
                                        "max_tokens": self.a.max_tokens, "base": self.a.base},
                "elapsed_s": round(time.time() - t0, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--thinking", choices=("record", "on", "off", "both"), default="record")
    ap.add_argument("--domains", default="chat,code,agent")
    ap.add_argument("--limit", type=int, default=0, help="max prompts to take from the file (0 = all)")
    ap.add_argument("--token-budget", type=int, default=0, help="stop after this many new prompt+completion tokens")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--skip-from", action="append", default=[],
                    help="earlier rounds' outputs: their keys are skipped too (repeatable)")
    a = ap.parse_args()

    domains = set(a.domains.split(","))
    recs = []
    with open(a.prompts) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("domain") in domains:
                recs.append(r)
    if a.limit:
        recs = recs[: a.limit]
    jobs = []
    for r in recs:
        modes = {"record": [bool(r.get("thinking"))], "on": [True], "off": [False], "both": [False, True]}[a.thinking]
        jobs += [(r, m) for m in modes]
    done = load_done(a.out)
    for path in a.skip_from:
        done |= load_done(path)
    todo = [(r, m) for r, m in jobs if key_of(r, m) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already in {a.out}{' / --skip-from' if a.skip_from else ''}, "
          f"{len(todo)} to run", flush=True)
    if not todo:
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    gen = Generator(a)
    lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "prompt": 0, "completion": 0, "length": 0, "t0": time.time()}
    out_fh = open(a.out, "a")
    err_fh = open(a.out + ".errors.jsonl", "a")

    def work(job):
        r, m = job
        last = None
        for attempt in range(a.retries + 1):
            try:
                return gen.run(r, m), None
            except Exception as e:  # noqa: BLE001
                last = repr(e)
                time.sleep(min(30, 2 ** attempt + random.random()))
        return None, last

    def budget_hit():
        return a.token_budget and stats["prompt"] + stats["completion"] >= a.token_budget

    it = iter(todo)
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        futs = {}
        for _ in range(a.concurrency):
            job = next(it, None)
            if job is not None:
                futs[ex.submit(work, job)] = job
        while futs:
            fin, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                job = futs.pop(f)
                res, err = f.result()
                with lock:
                    if res is not None:
                        out_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        stats["ok"] += 1
                        stats["prompt"] += len(res["prompt_token_ids"])
                        stats["completion"] += len(res["completion_token_ids"])
                        stats["length"] += res["finish_reason"] == "length"
                    else:
                        err_fh.write(json.dumps({"key": key_of(*job), "error": err, "t": time.time()}) + "\n")
                        err_fh.flush()
                        stats["err"] += 1
                    n = stats["ok"] + stats["err"]
                    if n % 25 == 0 or n == len(todo):
                        dt = time.time() - stats["t0"]
                        print(f"[{n}/{len(todo)}] ok {stats['ok']} err {stats['err']} truncated {stats['length']} "
                              f"prompt {stats['prompt']} completion {stats['completion']} tok "
                              f"({stats['completion'] / dt:.0f} gen tok/s, {dt / 60:.1f} min)", flush=True)
                if not budget_hit():
                    nxt = next(it, None)
                    if nxt is not None:
                        futs[ex.submit(work, nxt)] = nxt
    out_fh.close()
    err_fh.close()
    dt = time.time() - stats["t0"]
    print(json.dumps({"ok": stats["ok"], "errors": stats["err"], "truncated": stats["length"],
                      "prompt_tokens": stats["prompt"], "completion_tokens": stats["completion"],
                      "wall_min": round(dt / 60, 1), "gen_tok_s": round(stats["completion"] / max(dt, 1e-9), 1),
                      "ids_mode": gen.mode, "budget_hit": bool(budget_hit())}), flush=True)


if __name__ == "__main__":
    main()
