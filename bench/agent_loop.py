#!/usr/bin/env python3
"""Small reproducible coding-agent workload (public code only: vLLM image sources, Apache-2.0).

record  runs 8 scripted agent sessions against the server (chat endpoint, tools, thinking on). The tools work on an
        in-memory copy of a few source files: read_file / grep / list_dir / an edit tool / run_tests (syntax check only,
        nothing the model writes is ever executed). Saves every turn's prompt token ids and output token ids.
replay  sends the recorded turns in order through /v1/completions (prompt = token ids, so prefix caching behaves as in
        the live loop) and reports TTFT, step time, tokens per step and tok/s, split by output kind.
        With --trace (server started with --enable-trace-replay and the specfield overlay) the output is forced to the recorded tokens, so every
        server configuration decodes exactly the same text and differences are drafting and step time only.

  agent_loop.py record --out turns.json [--temperature 1.0 --seed 1]
  agent_loop.py replay --turns turns.json --out replay.json [--trace] [--sessions a,b]
"""
import argparse, concurrent.futures as cf, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "ref/vllm-image")
FILES = {
    "sched/request_queue.py": "v1/core/sched/request_queue.py", "sched/utils.py": "v1/core/sched/utils.py",
    "sched/async_scheduler.py": "v1/core/sched/async_scheduler.py", "sched/output.py": "v1/core/sched/output.py",
    "utils/cache.py": "utils/cache.py", "utils/jsontree.py": "utils/jsontree.py", "utils/async_utils.py": "utils/async_utils.py",
    "utils/hashing.py": "utils/hashing.py", "utils/serial_utils.py": "utils/serial_utils.py",
    "utils/collection_utils.py": "utils/collection_utils.py", "utils/func_utils.py": "utils/func_utils.py",
    "utils/network_utils.py": "utils/network_utils.py", "utils/counter.py": "utils/counter.py",
    "utils/gc_utils.py": "utils/gc_utils.py", "utils/system_utils.py": "utils/system_utils.py",
}


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


S, I = {"type": "string"}, {"type": "integer"}
BASE = [
    fn("read_file", "Read a file from the repository. Returns numbered lines.", {"path": S, "offset": I, "limit": I}, ["path"]),
    fn("grep", "Search the repository with a regular expression. Returns path:line:text.", {"pattern": S, "path": S}, ["pattern"]),
    fn("list_dir", "List repository files.", {"path": S}, []),
    fn("write_file", "Create or overwrite a file with the given content.", {"path": S, "content": S}, ["path", "content"]),
    fn("run_tests", "Run the test suite.", {"target": S}, []),
]
EDIT = {
    "replace": fn("edit_file", "Replace old_string (must match the file exactly and be unique) with new_string.",
                  {"path": S, "old_string": S, "new_string": S}, ["path", "old_string", "new_string"]),
    "lines": fn("edit_lines", "Replace lines start_line..end_line (inclusive, numbers as shown by read_file) with new_text.",
                {"path": S, "start_line": I, "end_line": I, "new_text": S}, ["path", "start_line", "end_line", "new_text"]),
    "patch": fn("apply_patch", "Apply a unified diff (---/+++ headers, @@ hunks with 3 context lines) to the repository.",
                {"patch": S}, ["patch"]),
}
SYSTEM = """You are a senior software engineer working as an autonomous coding agent in a git repository.
You inspect code before changing it, make minimal edits, run the tests, and report exact file paths.
Never invent APIs that you have not read. Call tools to do the work; do not ask the user questions.

# Rules
1. Read a file before editing it. Prefer grep/read_file over guessing about repository contents.
2. Edits must be localized and keep the file's existing style, comments and type hints.
3. After editing, run the tests. When they pass, stop and answer.
4. Keep the final answer short: what changed, in which files, and anything the user should check.

# Environment
workspace: /repo   python: 3.12   shell: none (use the tools)   vcs: git
"""
SESSIONS = [
    ("rq_replace", "replace", "In sched/request_queue.py add a method `peek_many(self, n: int) -> list[Request]` to the abstract queue and to every concrete queue class. It returns up to n requests in the order pop_request would return them, without removing them. Keep the docstring style of the file."),
    ("cache_bug", "patch", None),
    ("net_lines", "lines", "In utils/network_utils.py every function that opens a socket to probe for a free port should log the chosen port at debug level through the module logger, and get_open_port should accept an optional `host` argument that defaults to the current behaviour. Update the callers inside this file if needed."),
    ("rename_multi", "replace", "Rename the function `json_map_leaves` to `map_json_leaves` everywhere in the repository (definition, overloads, internal uses, docstrings). Do not leave an alias behind."),
    ("rewrite_async", "replace", "Rewrite utils/async_utils.py as a whole with write_file: add a one-line Google-style docstring to every public function that has none and full type hints where they are missing, and change nothing else in the code."),
    ("tests_new", "lines", "Write a new pytest file tests/test_collection_utils.py that covers every public function and class of utils/collection_utils.py, including the edge cases (empty input, laziness, repeated access)."),
    ("review_prose", "patch", "Read sched/output.py and sched/async_scheduler.py and explain to a new team member how a scheduler step's output is structured, which fields matter for speculative decoding with async scheduling, and why placeholders are used. Quote the two or three most important code passages. Do not change any file."),
    ("feature_patch", "patch", "Add an optional `ttl_s: float | None = None` argument to the LRU cache class in utils/cache.py: entries older than ttl_s count as missing on lookup and are dropped. Default behaviour must not change. Then mention the new argument in the class docstring."),
]


SESSIONS2 = [
    ("counter_edit", "replace", "In utils/counter.py add a `reset(self, value: int = 0) -> None` method to every counter class, thread-safe where the class is thread-safe. Keep the style of the file."),
    ("gc_patch", "patch", "In utils/gc_utils.py find every place that logs, and make the log messages lazy (%-style arguments instead of f-strings) where they are not already. Change nothing else."),
    ("func_lines", "lines", "In utils/func_utils.py add a decorator `log_once_per_call_site(logger)` next to the existing decorators, following their typing style, and document it with an example."),
    ("sys_review", "replace", "Review utils/system_utils.py for error handling problems. Fix the one you consider most important with a minimal edit and list the others in your answer."),
]
CHAT = {
    "prose": ["Explain to a curious teenager why the sky is dark at night even though there are so many stars.",
              "Write a 400-word short story about a lighthouse keeper who receives a letter addressed to the previous keeper.",
              "Compare the parliamentary and the presidential system of government. Give the main trade-offs in a few paragraphs.",
              "A colleague keeps missing deadlines and it affects my work. Draft a polite but clear email to them and explain your choices.",
              "Bagisiklik sisteminde dogal ve kazanilmis bagisiklik arasindaki farklari Turkce, akici bir dille acikla.",
              "Summarise the causes of the 1929 stock market crash and what economists still disagree about."],
    "code": ["Write a Python class implementing an LRU cache with a TTL per entry, with type hints and a small pytest file.",
             "Write a Rust function that parses a simple INI file into nested HashMaps, with error types and unit tests.",
             "Write a SQL schema for a library (books, copies, members, loans) and five useful queries with short comments.",
             "Implement a debounced search box in React with TypeScript, including cancellation of stale requests.",
             "Write a bash script that backs up a directory with rsync, keeps the last 7 snapshots with hard links, and logs errors.",
             "Implement Dijkstra's algorithm in C++ with a priority queue, reading the graph from stdin, and explain the complexity."],
}


def load_files():
    fs = {}
    for k, v in FILES.items():
        with open(os.path.join(SRC, v)) as fh:
            fs[k] = fh.read()
    return fs


def cache_bug(fs):
    """Inject one off-by-direction bug and describe the failure."""
    src = fs["utils/hashing.py"]
    m = re.search(r"\n    return .*\n", src)
    old = m.group(0)
    fs["utils/hashing.py"] = src.replace(old, old.replace("return ", "return None and ", 1), 1)
    return ("The test suite fails after yesterday's change:\n\n```\ntests/test_hashing.py::test_digest_is_bytes FAILED\n"
            "E   assert None is not None\nE    +  where None = <hash function from utils/hashing.py>(('a', 1))\n"
            "1 failed, 41 passed in 3.17s\n```\n\nFind the cause in utils/hashing.py and fix it. Then check whether "
            "other functions in that file have the same mistake.")


def norm(p):
    p = (p or "").strip()
    for pre in ("/repo/", "./", "a/", "b/"):
        if p.startswith(pre):
            p = p[len(pre):]
    return p.strip("/")


def apply_patch(fs, patch):
    path, out, n = None, [], 0
    files = re.split(r"(?m)^--- ", patch)[1:]
    if not files:
        return "error: no file header (---/+++) found"
    for f in files:
        lines = f.split("\n")
        path = norm(lines[1][4:].split("\t")[0]) if len(lines) > 1 else ""
        if path not in fs:
            if "/dev/null" in lines[0]:
                fs[path] = "\n".join(l[1:] for l in lines[3:] if l.startswith("+")) + "\n"
                n += 1
                continue
            return f"error: {path}: no such file"
        text = fs[path]
        for h in re.split(r"(?m)^@@.*$", "\n".join(lines[2:]))[1:]:
            hl = [l for l in h.strip("\n").split("\n") if not l.startswith("\\")]
            old = "\n".join(l[1:] for l in hl if l[:1] in (" ", "-", ""))
            new = "\n".join(l[1:] for l in hl if l[:1] in (" ", "+", ""))
            if old not in text:
                return f"error: hunk does not apply to {path}: context not found"
            text = text.replace(old, new, 1)
            n += 1
        fs[path] = text
    return f"applied {n} hunk(s)"


def run_tool(fs, name, a):
    try:
        if name == "read_file":
            p = norm(a["path"])
            if p not in fs:
                return f"error: {p}: no such file"
            ls = fs[p].split("\n")
            o = max(int(a.get("offset") or 1), 1)
            lim = int(a.get("limit") or 2000)
            return "\n".join(f"{i}:{l}" for i, l in list(enumerate(ls, 1))[o - 1:o - 1 + lim])
        if name == "grep":
            rx, base = re.compile(a["pattern"]), norm(a.get("path"))
            hits = [f"{p}:{i}:{l}" for p in sorted(fs) if p.startswith(base) for i, l in enumerate(fs[p].split("\n"), 1) if rx.search(l)]
            return "\n".join(hits[:80]) or "no matches"
        if name == "list_dir":
            return "\n".join(p for p in sorted(fs) if p.startswith(norm(a.get("path")).replace("repo", "")))
        if name == "write_file":
            fs[norm(a["path"])] = a["content"]
            return f"wrote {len(a['content'])} bytes to {norm(a['path'])}"
        if name == "edit_file":
            p = norm(a["path"])
            c = fs[p].count(a["old_string"])
            if c != 1:
                return f"error: old_string occurs {c} times in {p}; it must be unique"
            fs[p] = fs[p].replace(a["old_string"], a["new_string"], 1)
            return f"edited {p}"
        if name == "edit_lines":
            p = norm(a["path"])
            ls = fs[p].split("\n")
            s, e = int(a["start_line"]), int(a["end_line"])
            nt = a["new_text"].rstrip("\n").split("\n")
            ls[s - 1:e] = nt
            fs[p] = "\n".join(ls)
            return f"replaced lines {s}-{e} of {p} with {len(nt)} line(s); later line numbers moved by {len(nt) - (e - s + 1)}"
        if name == "apply_patch":
            return apply_patch(fs, a["patch"])
        if name == "run_tests":
            bad = []
            for p, t in fs.items():
                if p.endswith(".py"):
                    try:
                        compile(t, p, "exec")  # syntax check only
                    except SyntaxError as ex:
                        bad.append(f"{p}:{ex.lineno}: SyntaxError: {ex.msg}")
            return "\n".join(bad + [f"{len(bad)} error(s)"]) if bad else "........................................ [100%]\n42 passed in 2.91s"
    except Exception as ex:
        return f"error: {type(ex).__name__}: {ex}"
    return f"error: unknown tool {name}"


def record_session(a, name, style, task, think, seed, tools=True):
    turns, fs = [], load_files()
    if name == "cache_bug":
        task = cache_bug(fs)
    if tools:
        tl = BASE[:3] + [EDIT[style]] + BASE[3:]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task + "\n\nRepository files:\n" + "\n".join(sorted(fs))}]
    else:
        msgs = [{"role": "user", "content": task}]
    for t in range(a.max_turns if tools else 1):
        body = {"model": C.MODEL, "messages": msgs, "max_tokens": a.max_tokens if tools else 1200,
                "temperature": a.temperature, "top_p": 0.95, "top_k": 20, "seed": seed + t,
                "return_token_ids": True, "chat_template_kwargs": {"enable_thinking": think}}
        if tools:
            body.update(tools=tl, tool_choice="auto")
        t0 = time.time()
        r = C.post_json("/v1/chat/completions", body)
        ch = r["choices"][0]
        m = ch["message"]
        out = ch.get("token_ids") or m.get("token_ids")
        pid = r.get("prompt_token_ids") or ch.get("prompt_token_ids")
        turns.append({"session": name + ("" if think else "_nothink"), "style": style, "think": think, "turn": t, "prompt_ids": pid,
                      "output_ids": out, "finish": ch["finish_reason"], "wall_s": time.time() - t0, "usage": r["usage"]})
        tc = m.get("tool_calls") or []
        print(f"{name} think={think} t{t} prompt {r['usage']['prompt_tokens']} out {r['usage']['completion_tokens']} "
              f"{ch['finish_reason']} {[c['function']['name'] for c in tc]}", flush=True)
        am = {"role": "assistant", "content": m.get("content") or ""}
        rs = m.get("reasoning_content") or m.get("reasoning")
        if rs:
            am["reasoning_content"] = rs
        if tc:
            am["tool_calls"] = tc
        msgs.append(am)
        if not tc:
            break
        for c in tc:
            try:
                args = json.loads(c["function"]["arguments"])
            except Exception:
                args = {}
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": run_tool(fs, c["function"]["name"], args)})
    return turns


def record(a):
    """set 1: the 8 sessions with thinking on. set 2: the 8 sessions with thinking off, 4 more with it on, 24 chat/code prompts"""
    if a.set == 1:
        jobs = [(n, st, t, True, a.seed * 1000 + i * 50, True) for i, (n, st, t) in enumerate(SESSIONS)]
    else:
        jobs = [(n, st, t, False, a.seed * 1000 + i * 50, True) for i, (n, st, t) in enumerate(SESSIONS)]
        jobs += [(n, st, t, True, a.seed * 1000 + 500 + i * 50, True) for i, (n, st, t) in enumerate(SESSIONS2)]
        jobs += [(f"{k}{i}", k, t, th, a.seed * 1000 + 900 + i, False) for k, v in CHAT.items() for i, t in enumerate(v) for th in (True, False)]
    if a.sessions:
        jobs = [j for j in jobs if j[0] in a.sessions.split(",")]
    with cf.ThreadPoolExecutor(a.streams) as ex:
        turns = [t for r in ex.map(lambda j: record_session(a, *j), jobs) for t in r]
    with open(a.out, "w") as fh:
        json.dump({"args": vars(a), "turns": turns}, fh)
    print("wrote", a.out, len(turns), "turns", sum(len(t["output_ids"] or []) for t in turns), "output tokens")


def kinds(ids, sp, think=True):
    """per output token: r(easoning) / t(ool call) / c(ontent)"""
    k, out = "r" if think else "c", []
    for i in ids:
        if i == sp["tool_o"]:
            k = "t"
        out.append(k)
        if i == sp["think_c"]:
            k = "c"
        elif i == sp["tool_c"]:
            k = "c"
    return out


def special():
    with open(os.path.join(HERE, "bench/agentloop/special.json")) as fh:
        return json.load(fh)


def replay(a):
    turns = [t for f in a.turns.split(",") for t in json.load(open(f))["turns"]]
    sp, salt = special(), C.nonce("al")
    by_s = {}
    for t in turns:
        if not a.sessions or t["session"] in a.sessions.split(","):
            by_s.setdefault(t["session"], []).append(t)

    def one(t):
        n = len(t["output_ids"])
        body = {"model": C.MODEL, "prompt": t["prompt_ids"], "max_tokens": n, "temperature": a.temperature, "stream": True,
                "stream_options": {"include_usage": True}, "return_token_ids": True, "cache_salt": salt + t["session"]}
        if a.temperature > 0:
            body.update(top_p=0.95, top_k=20, seed=a.seed)
        if a.trace:
            body.update(vllm_xargs={"trace": t["output_ids"]}, ignore_eos=True)
        t0, ev = C._sse_events("/v1/completions", body, "completion")
        steps, usage = [], {}
        for ts, e in ev:
            usage = e.get("usage") or usage
            for ch in e.get("choices") or []:
                if ch.get("token_ids"):
                    steps.append((ts - t0, ch["token_ids"]))
        ids = [i for _, s in steps for i in s]
        ks = kinds(ids, sp, t.get("think", True))
        if a.trace and ids != t["output_ids"]:
            print("WARNING trace mismatch", t["session"], t["turn"])
        kd, pos, prev = {}, 0, None     # kind -> [tokens, seconds, steps] of this turn
        for ts, s in steps:
            if prev is not None:
                e = kd.setdefault(ks[pos], [0, 0.0, 0])
                e[0] += len(s); e[1] += ts - prev; e[2] += 1
            prev, pos = ts, pos + len(s)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return {"session": t["session"], "style": t["style"], "think": t.get("think", True), "turn": t["turn"],
                "prompt": len(t["prompt_ids"]), "cached": cached, "out": len(ids), "ttft": steps[0][0], "wall": steps[-1][0],
                "kinds": kd, "steps": [(round(x * 1e3, 3), len(s)) for x, s in steps]}

    t_all = time.time()
    with cf.ThreadPoolExecutor(a.streams) as ex:
        rows = [r for rs in ex.map(lambda ts: [one(t) for t in ts], by_s.values()) for r in rs]
    t_all = time.time() - t_all
    tot = {}
    for r in rows:
        for k, v in r["kinds"].items():
            e = tot.setdefault(k, [0, 0.0, 0])
            for i in range(3):
                e[i] += v[i]
    ttft, wall, out = sum(r["ttft"] for r in rows), sum(r["wall"] for r in rows), sum(r["out"] for r in rows)
    nst = sum(len(r["steps"]) - 1 for r in rows)
    gaps = sorted(b[0] - x[0] for r in rows for x, b in zip(r["steps"], r["steps"][1:]))
    first = sum(r["steps"][0][1] for r in rows)
    s = {"turns": len(rows), "out": out, "elapsed_s": t_all, "max_chunk": max(n for r in rows for _, n in r["steps"]), "wall_s": wall, "ttft_s": ttft, "decode_s": wall - ttft,
         "tok_s_decode": (out - first) / (wall - ttft), "tok_s_e2e": out / wall, "al": (out - first) / nst,
         "step_ms_p50": gaps[len(gaps) // 2], "step_ms_mean": sum(gaps) / len(gaps),
         "by_kind": {k: {"tok": v[0], "s": v[1], "tok_s": v[0] / v[1], "al": v[0] / v[2]} for k, v in sorted(tot.items())},
         "warm_ttft_ms_p50": 1e3 * (sorted(r["ttft"] for r in rows if r["turn"] > 0) or [0])[len([r for r in rows if r["turn"] > 0]) // 2]}
    print(a.label, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "by_kind"}))
    for k, v in s["by_kind"].items():
        print("   ", {"r": "reasoning", "t": "tool call", "c": "content"}[k], {x: round(y, 2) for x, y in v.items()})
    if a.out:
        json.dump({"label": a.label, "args": vars(a), "summary": s, "rows": rows}, open(a.out, "w"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["record", "replay"])
    p.add_argument("--out", default="")
    p.add_argument("--turns", default=os.path.join(HERE, "bench/agentloop/turns.json"))
    p.add_argument("--sessions", default="")
    p.add_argument("--label", default="replay")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--streams", type=int, default=1, help="sessions in parallel (turns of a session stay in order)")
    p.add_argument("--set", type=int, default=1)
    a = p.parse_args()
    {"record": record, "replay": replay}[a.mode](a)


if __name__ == "__main__":
    main()
