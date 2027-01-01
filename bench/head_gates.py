#!/usr/bin/env python3
"""[headscreen] client for the merged build: every request type alone, then all of them mixed with covered streams.
The server must run with EXTRA_ENV=-e,QWEN4_HEADSCREEN_CHECK=1: it then also computes the full head for every screened call and
prints "[headscreen check] ... WRONG ROWS n". usage: head_gates.py; then  docker logs qwen4-w4a16 | grep 'headscreen check' | tail -2

  head_gates.py repeat   for a DET=1 server (no CHECK needed). bench/det_check.py and greedy_ref.py ask for logprobs, which always
                         take the full head, so they never test the screen. This one repeats greedy and seeded requests without
                         logprobs (must be identical) and compares greedy with the same request with logprobs (full head; cuBLAS
                         adds in another order, so a rare late divergence at a bf16 near-tie is not an error)."""
import concurrent.futures as cf, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ASK = ["Write a Python function that parses an INI file, with type hints.", "Explain how a B-tree splits a node.",
       "Write a short story about a lighthouse keeper.", "List ten sorting algorithms with their complexity."]
TOOL = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]}
COVERED = {"greedy": dict(temperature=0), "server defaults": {}, "temperature 0.3": dict(temperature=0.3), "min_p": dict(min_p=0.05),
           "greedy min_tokens": dict(temperature=0, min_tokens=100), "tools auto": dict(tools=TOOL, tool_choice="auto")}
FULL = {"logprobs": dict(temperature=0, logprobs=True, top_logprobs=20), "presence": dict(presence_penalty=1.5),
        "repetition": dict(repetition_penalty=1.05), "logit_bias": dict(temperature=0, logit_bias={"1000": 5}),
        "json schema": dict(temperature=0, response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": SCHEMA}}),
        "tool required": dict(temperature=0, tools=TOOL, tool_choice="required"), "no top_k": dict(top_k=-1), "top_k 50": dict(top_k=50)}


def one(name, extra, i=0, n=200):
    ask = "Give a person as JSON with name and age." if name == "json schema" else "Read setup.py with the tool." if "tool" in name else ASK[i % 4]
    r = C.post_json("/v1/chat/completions", {"model": C.MODEL, "messages": [{"role": "user", "content": C.nonce("hg") + ask}],
                    "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False}, **extra})
    ch, err = r["choices"][0], None
    m = ch["message"]
    if name == "logprobs":
        lp = [t["top_logprobs"] for t in ch["logprobs"]["content"]]
        if any(len(t) < 20 or min(x["logprob"] for x in t) < -1e6 for t in lp):
            err = "top_logprobs incomplete: the screened head was used"
    elif name == "json schema":
        d = json.loads(m["content"])
        err = None if set(d) >= {"name", "age"} else "schema"
    elif name == "tool required" and not m.get("tool_calls"):
        err = "no tool call"
    return name, r["usage"]["completion_tokens"], err


def repeat():
    import det_check as D
    import uuid
    bad = 0
    for i, p in enumerate(D.PROMPTS):
        def go(**kw):
            body = {"model": C.MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 256, "ignore_eos": True,
                    "return_token_ids": True, "cache_salt": uuid.uuid4().hex, "chat_template_kwargs": {"enable_thinking": False}, **kw}
            return C.post_json("/v1/chat/completions", body)["choices"][0]["token_ids"]
        g = [go(temperature=0) for _ in range(3)]
        s = [go(temperature=1.0, seed=7) for _ in range(3)]
        f = go(temperature=0, logprobs=True, top_logprobs=1)
        ok = g[0] == g[1] == g[2] and s[0] == s[1] == s[2]
        bad += not ok
        d = next((j for j, (a, b) in enumerate(zip(g[0], f)) if a != b), None)
        print(f"p{i}: 3 greedy runs equal {g[0] == g[1] == g[2]}, 3 seeded runs equal {s[0] == s[1] == s[2]}, "
              f"first token different from the full-head request: {d}", flush=True)
    print("PASS" if not bad else f"FAIL {bad}")


if sys.argv[1:] == ["repeat"]:
    repeat()
    sys.exit()
bad = 0
for group in (COVERED, FULL):
    for k, v in group.items():
        name, n, err = one(k, v)
        bad += err is not None
        print(f"alone  {name:20s} {n:4d} tokens {err or 'ok'}", flush=True)
for streams in (4, 8):  # covered requests only: 32 and 64 rows per step on the agent profile
    with cf.ThreadPoolExecutor(streams) as ex:
        out = list(ex.map(lambda j: one(*j, n=400), [(k, v, i) for i in range(4) for k, v in COVERED.items()]))
    print(f"covered only, {streams} streams: {sum(n for _, n, _ in out)} tokens", flush=True)
jobs = [(k, v, i) for i in range(3) for k, v in [*COVERED.items(), *FULL.items()]]
with cf.ThreadPoolExecutor(8) as ex:
    for name, n, err in ex.map(lambda j: one(*j), jobs):
        bad += err is not None
        if err:
            print("mixed", name, err)
print(f"{len(jobs)} mixed requests done;", "PASS" if not bad else f"FAIL {bad}", "(now check WRONG ROWS 0 in the server log)")
