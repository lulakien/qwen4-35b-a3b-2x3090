#!/usr/bin/env python3
"""Build the prompt pool for DFlash2 drafter self-distillation (notes/drafter-training.md, section 4).

Mix (study): ~60% chat/prose, ~25% code, ~15% agent/tool. Each record is one chat request for gen_data.py:

  {"id", "source", "domain": chat|code|agent, "messages": [...OpenAI messages...], "tools": [...] | null,
   "thinking": bool, "split": train|eval}

Sources (all local; licences in the runbook):
  chat   HuggingFaceH4/ultrachat_200k train_sft shard 0 (MIT)       ~/ai/data/vocabfreq/ultrachat
         70% first user turn; 30% a later user turn with the dataset's earlier turns as (off-policy) history
  code   m-a-p/CodeFeedback-Filtered-Instruction (Apache-2.0)       ~/ai/data/vocabfreq/codefeedback
  agent  Team-ACE/ToolACE (Apache-2.0): user turn + its tool list (converted to OpenAI tools)
         NousResearch/hermes-function-calling-v1 (Apache-2.0): single-turn tool calls, and multi-turn
           (user -> assistant tool_calls -> tool results -> generate the final answer)
         synthetic coding agent: a CodeFeedback task + a fixed read/write/run/search tool set

Dedup: exact match on the normalized final user message (and on the whole conversation for multi-turn).
Decontamination: drops prompts that contain the opening of any bench/data/*.jsonl prompt (the AL eval sets).
Thinking: each record gets thinking on with probability --think-frac (gen_data.py can override).
Held-out eval split: --eval-frac of every (domain, source) bucket, at least --eval-min.

usage: prep_prompts.py [--out ~/ai/data/drafter/prompts] [--train 24000] [--seed 0]
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

HOME = os.path.expanduser("~")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ULTRACHAT = f"{HOME}/ai/data/vocabfreq/ultrachat/data"
CODEFEEDBACK = f"{HOME}/ai/data/vocabfreq/codefeedback/CodeFeedback-Filtered-Instruction.jsonl"
TOOLACE = f"{HOME}/ai/data/drafter/raw/toolace/data.json"
HERMES_SINGLE = f"{HOME}/ai/data/drafter/raw/hermes_fc/func-calling-singleturn.json"
HERMES_MULTI = f"{HOME}/ai/data/drafter/raw/hermes_fc/func-calling.json"

MIX = {"chat": 0.60, "code": 0.25, "agent": 0.15}
AGENT_MIX = {"toolace": 0.35, "hermes_single": 0.15, "hermes_multi": 0.15, "code_agent": 0.35}
MAX_PROMPT_CHARS = 12000  # keeps prompts well under ~4K tokens, leaving room for the answer in 8K

CODE_AGENT_SYSTEM = (
    "You are an autonomous software engineering agent working in a Linux workspace at /workspace. "
    "Use the provided tools to inspect files, write code and run commands. Prefer small, verifiable steps: "
    "write the solution to a file, run it or its tests, and fix any errors before reporting back."
)
CODE_AGENT_TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a UTF-8 text file from the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to /workspace."},
            "start_line": {"type": "integer", "description": "First line to return (1-based)."},
            "end_line": {"type": "integer", "description": "Last line to return (inclusive)."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file in the workspace with the given content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to /workspace."},
            "content": {"type": "string", "description": "Full file content."}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_command", "description": "Run a shell command in /workspace and return stdout, stderr and the exit code.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The bash command line to run."},
            "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60)."}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "search_code", "description": "Search the workspace for a regular expression (ripgrep syntax).",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Regular expression to search for."},
            "path": {"type": "string", "description": "Directory or file to search (default: workspace root)."}},
            "required": ["pattern"]}}},
]


def norm(text):
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def key_of(messages):
    return hashlib.sha1(json.dumps([norm(m.get("content") or "") for m in messages]).encode()).hexdigest()


def last_user(messages):
    return next((m.get("content") or "" for m in reversed(messages) if m["role"] == "user"), "")


# ------------------------------------------------------------------ sources
def load_ultrachat(rng, want):
    import pyarrow.parquet as pq

    files = sorted(os.path.join(ULTRACHAT, f) for f in os.listdir(ULTRACHAT) if f.endswith(".parquet"))
    rows = []
    for path in files:
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["messages"]).to_pylist():
                rows.append(r["messages"])
    rng.shuffle(rows)
    out = []
    for i, conv in enumerate(rows):
        conv = [{"role": m["role"], "content": m["content"]} for m in conv if m.get("content")]
        users = [j for j, m in enumerate(conv) if m["role"] == "user"]
        if not users:
            continue
        if i % 10 < 3 and len(users) >= 2:  # 30%: continue a multi-turn conversation
            j = users[rng.randrange(1, len(users))]
            msgs, src = conv[: j + 1], "ultrachat_multi"
        else:
            msgs, src = conv[:1], "ultrachat"
        if msgs[0]["role"] != "user" or any(m["role"] not in ("user", "assistant") for m in msgs):
            continue
        out.append({"source": src, "domain": "chat", "messages": msgs, "tools": None})
        if len(out) >= want:
            break
    return out


def load_codefeedback(rng, want):
    rows = []
    with open(CODEFEEDBACK) as fh:
        for line in fh:
            try:
                q = json.loads(line).get("query")
            except json.JSONDecodeError:
                continue
            if q:
                rows.append(q)
    rng.shuffle(rows)
    return rows[: want]


def _fix_schema(node):
    """ToolACE uses Python-ish JSON-schema type names ("dict", "list", "int", ...)."""
    types = {"dict": "object", "list": "array", "int": "integer", "float": "number", "str": "string",
             "bool": "boolean", "tuple": "array", "any": "string"}
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = types.get(v.lower(), v)
            elif k == "required" and v is None:
                continue
            else:
                out[k] = _fix_schema(v)
        return out
    if isinstance(node, list):
        return [_fix_schema(v) for v in node]
    return node


def _fn_name(name):
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name.strip())[:64] or "tool"


def load_toolace(rng):
    data = json.load(open(TOOLACE))
    out = []
    marker = "Here is a list of functions in JSON format that you can invoke:"
    dec = json.JSONDecoder()
    for x in data:
        conv = x.get("conversations") or []
        if not conv or conv[0].get("from") != "user":
            continue
        sysmsg = x.get("system") or ""
        at = sysmsg.find(marker)
        if at < 0:
            continue
        at = sysmsg.find("[", at)
        try:
            funcs, _ = dec.raw_decode(sysmsg[at:])
        except (ValueError, json.JSONDecodeError):
            continue
        tools = []
        for f in funcs:
            if not isinstance(f, dict) or "name" not in f:
                continue
            params = _fix_schema(f.get("parameters") or {"type": "object", "properties": {}})
            if params.get("type") != "object":
                params = {"type": "object", "properties": {}}
            tools.append({"type": "function", "function": {
                "name": _fn_name(f["name"]), "description": f.get("description", ""), "parameters": params}})
        if tools:
            out.append({"source": "toolace", "domain": "agent",
                        "messages": [{"role": "user", "content": conv[0]["value"]}], "tools": tools})
    rng.shuffle(out)
    return out


_TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TR = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def _hermes_tools(x):
    tools = x.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return None
    return tools if isinstance(tools, list) and tools else None


def load_hermes_single(rng):
    out = []
    for x in json.load(open(HERMES_SINGLE)):
        tools = _hermes_tools(x)
        users = [t for t in x.get("conversations", []) if t.get("from") == "human"]
        if tools and users:
            out.append({"source": "hermes_single", "domain": "agent",
                        "messages": [{"role": "user", "content": users[0]["value"]}], "tools": tools})
    rng.shuffle(out)
    return out


def load_hermes_multi(rng):
    """user -> assistant tool_calls -> tool results; the model writes the answer that follows."""
    out = []
    for x in json.load(open(HERMES_MULTI)):
        tools = _hermes_tools(x)
        conv = [t for t in x.get("conversations", []) if t.get("from") != "system"]
        if not tools or len(conv) < 3 or [t["from"] for t in conv[:3]] != ["human", "gpt", "tool"]:
            continue
        calls = []
        for i, blob in enumerate(_TC.findall(conv[1]["value"])):
            try:
                c = json.loads(blob)
            except json.JSONDecodeError:
                calls = []
                break
            calls.append({"id": f"call_{i}", "type": "function", "function": {
                "name": c.get("name", "tool"), "arguments": json.dumps(c.get("arguments", {}), ensure_ascii=False)}})
        results = _TR.findall(conv[2]["value"])
        if not calls or len(results) != len(calls):
            continue
        msgs = [{"role": "user", "content": conv[0]["value"]},
                {"role": "assistant", "content": "", "tool_calls": calls}]
        for c, r in zip(calls, results):
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": r})
        out.append({"source": "hermes_multi", "domain": "agent", "messages": msgs, "tools": tools})
    rng.shuffle(out)
    return out


def code_agent(query):
    return {"source": "code_agent", "domain": "agent", "tools": CODE_AGENT_TOOLS,
            "messages": [{"role": "system", "content": CODE_AGENT_SYSTEM},
                         {"role": "user", "content": query.strip() + "\n\nWork in /workspace. Save the solution "
                          "to a file, run it (or its tests) with the tools, and summarize what you did."}]}


# ------------------------------------------------------------------ main
def bench_openings():
    out = []
    d = os.path.join(ROOT, "bench", "data")
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if name.endswith(".jsonl"):
            for line in open(os.path.join(d, name)):
                p = norm(json.loads(line).get("prompt", ""))
                if len(p) >= 40:
                    out.append(p[:120])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"{HOME}/ai/data/drafter/prompts")
    ap.add_argument("--train", type=int, default=24000, help="train prompts (eval comes on top)")
    ap.add_argument("--eval-frac", type=float, default=0.02)
    ap.add_argument("--eval-min", type=int, default=25)
    ap.add_argument("--think-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    want = {d: round(a.train * f) for d, f in MIX.items()}
    agent_want = {s: round(want["agent"] * f) for s, f in AGENT_MIX.items()}
    over = 1.25 + a.eval_frac  # head-room for dedup / filters / eval

    pools = {}
    pools["chat"] = load_ultrachat(rng, int(want["chat"] * over))
    code_q = load_codefeedback(rng, int((want["code"] + agent_want["code_agent"]) * over))
    n_code = int(want["code"] * over)
    pools["code"] = [{"source": "codefeedback", "domain": "code", "messages": [{"role": "user", "content": q}],
                      "tools": None} for q in code_q[:n_code]]
    pools["toolace"] = load_toolace(rng)
    pools["hermes_single"] = load_hermes_single(rng)
    pools["hermes_multi"] = load_hermes_multi(rng)
    pools["code_agent"] = [code_agent(q) for q in code_q[n_code:]]

    banned = bench_openings()
    seen = set()
    stats = {}

    def admit(rec):
        msgs = rec["messages"]
        user = last_user(msgs)
        total = sum(len(m.get("content") or "") for m in msgs) + (len(json.dumps(rec["tools"])) if rec["tools"] else 0)
        if len(user.strip()) < 15 or total > MAX_PROMPT_CHARS:
            return "length"
        n = norm(user)
        if any(b in n for b in banned):
            return "bench"
        k = key_of([{"content": user}]) if rec["source"] not in ("ultrachat_multi", "hermes_multi") else key_of(msgs)
        if k in seen:
            return "dup"
        seen.add(k)
        return None

    buckets = {}
    for name, pool in pools.items():
        for rec in pool:
            why = admit(rec)
            st = stats.setdefault(rec["source"], {"in": 0, "kept": 0, "length": 0, "bench": 0, "dup": 0})
            st["in"] += 1
            if why:
                st[why] += 1
                continue
            st["kept"] += 1
            buckets.setdefault((rec["domain"], rec["source"]), []).append(rec)

    # per-domain train targets, split across sources by share of the domain
    targets = {}
    chat_multi = sum(len(v) for (d, s), v in buckets.items() if s == "ultrachat_multi")
    for (d, s), recs in buckets.items():
        if d == "agent":
            t = agent_want[s]
        elif d == "chat":
            share = 0.3 if s == "ultrachat_multi" else 0.7
            t = round(want["chat"] * share) if chat_multi else (want["chat"] if s == "ultrachat" else 0)
        else:
            t = want[d]
        targets[(d, s)] = t

    train, evals = [], []
    for (d, s), recs in sorted(buckets.items()):
        n_eval = max(a.eval_min, round(targets[(d, s)] * a.eval_frac))
        n_eval = min(n_eval, len(recs) // 5)
        ev, rest = recs[:n_eval], recs[n_eval:]
        tr = rest[: targets[(d, s)]]
        if len(tr) < targets[(d, s)]:
            print(f"note: {s} has {len(tr)} train prompts after filtering (wanted {targets[(d, s)]})",
                  file=sys.stderr)
        for split, part in (("eval", ev), ("train", tr)):
            for i, rec in enumerate(part):
                rec = dict(rec, split=split, thinking=rng.random() < a.think_frac)
                rec["id"] = f"{s}-{split}-{i:06d}"
                (evals if split == "eval" else train).append(rec)
    rng.shuffle(train)
    rng.shuffle(evals)

    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evals)):
        tmp = os.path.join(a.out, name + ".tmp")
        with open(tmp, "w") as fh:
            for r in rows:
                fh.write(json.dumps({k: r[k] for k in ("id", "source", "domain", "split", "thinking",
                                                        "messages", "tools")}, ensure_ascii=False) + "\n")
        os.replace(tmp, os.path.join(a.out, name))

    def summary(rows):
        out = {}
        for r in rows:
            b = out.setdefault(r["domain"], {"n": 0, "thinking": 0, "sources": {}})
            b["n"] += 1
            b["thinking"] += r["thinking"]
            b["sources"][r["source"]] = b["sources"].get(r["source"], 0) + 1
        return out

    meta = {"seed": a.seed, "train": summary(train), "eval": summary(evals), "filter_stats": stats,
            "mix_target": MIX, "agent_mix_target": AGENT_MIX, "think_frac": a.think_frac,
            "max_prompt_chars": MAX_PROMPT_CHARS, "bench_openings_banned": len(banned)}
    with open(os.path.join(a.out, "prompts_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({"train": len(train), "eval": len(evals), **{k: meta[k] for k in ("train", "eval")}},
                     indent=1))


if __name__ == "__main__":
    main()
