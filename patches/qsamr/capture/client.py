#!/usr/bin/env python3
"""Send one long prompt (vLLM sources from ref/vllm-image + project notes) with max_tokens=1."""
import json, os, sys, time, urllib.request
url, chars = sys.argv[1], int(sys.argv[2])
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
parts, n = [], 0
for base in ("notes", "ref/vllm-image/models/qwen4_exp", "ref/vllm-image/v1", "ref/vllm-image"):
    for d, _, fs in sorted(os.walk(os.path.join(root, base))):
        for f in sorted(fs):
            if not f.endswith((".py", ".md")):
                continue
            try:
                s = open(os.path.join(d, f), errors="ignore").read()
            except OSError:
                continue
            parts.append(f"\n### file: {os.path.relpath(os.path.join(d, f), root)}\n{s}")
            n += len(parts[-1])
            if n >= chars:
                break
        if n >= chars:
            break
    if n >= chars:
        break
text = ("Read the following source files and notes, then summarize the design.\n" + "".join(parts))[:chars]
body = json.dumps({"model": "qwen4-35b-a3b-w4a16", "prompt": text, "max_tokens": 1, "temperature": 0}).encode()
t0 = time.time()
req = urllib.request.Request(url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req, timeout=1200))
print("prompt tokens", resp["usage"]["prompt_tokens"], "time", round(time.time() - t0, 1), "s")
