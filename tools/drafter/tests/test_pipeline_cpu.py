#!/usr/bin/env python3
"""CPU end-to-end test of the data path: gen_data.py -> (tapdump overlay hook) -> dump_taps.py -> build_dataset.py
-> SpecForge's offline loader. No GPU, no vLLM: a mock OpenAI server stands in for vLLM and drives the REAL
patches/tapdump/tapdump.py hook with batched, chunked "prefill forwards" whose taps are a known function of
(token id, position, layer), so every byte of the final feature files can be checked.

What the mock reproduces from the vLLM side: chunked prefill (chunk budget MNBT), several requests' segments in
one forward (query_start_loc with padded trailing entries), CUDA-graph-style padding tokens after the last
segment, a dummy forward at "startup" and one garbage forward between requests, return_token_ids (or, with
--legacy, logprobs token_id:N + /tokenize), max_tokens=1 prompt-only requests with cache_salt.

usage: ~/ai/drafter-env/.venv/bin/python tools/drafter/tests/test_pipeline_cpu.py [--keep]
"""
import argparse
import hashlib
import http.server
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(TOOLS))
VENV_PY = sys.executable
LAYERS = (19, 23, 27, 31, 35)
HIDDEN = 2048
MNBT = 700  # prefill token budget per forward (small, to force chunking)


def fake_tap(ids, pos, layer):
    import torch

    base = torch.arange(HIDDEN, dtype=torch.float32) * 1e-4
    v = base[None, :] + ids.float()[:, None] * 1e-3 + pos.float()[:, None] * 1e-5 + float(layer)
    return v.to(torch.bfloat16)


def fake_tokens(text, lo, hi, salt):
    h = hashlib.sha256((salt + text).encode()).digest()
    n = lo + int.from_bytes(h[:4], "little") % (hi - lo)
    return [248045] + [100 + (b * 37 + i) % 240000 for i, b in enumerate((h * (n // len(h) + 1))[: n - 1])]


class Engine(threading.Thread):
    """Batches prefill chunks of concurrent requests like vLLM's scheduler and calls the tapdump hook."""

    def __init__(self, hook):
        super().__init__(daemon=True)
        self.hook = hook
        self.q = queue.Queue()
        self.active = []
        self.model = type("M", (), {"aux_hidden_state_layers": LAYERS})()
        self.steps = 0

    def submit(self, ids):
        ev = threading.Event()
        self.q.put({"ids": ids, "done": 0, "ev": ev})
        return ev

    def forward(self, segs, pad=3, max_reqs=8):
        import torch

        ids = torch.cat([s[0] for s in segs] + [torch.zeros(pad, dtype=torch.long)])
        pos = torch.cat([s[1] for s in segs] + [torch.zeros(pad, dtype=torch.long)])
        qsl = [0]
        for s in segs:
            qsl.append(qsl[-1] + len(s[0]))
        qsl += [qsl[-1]] * (max_reqs + 1 - len(qsl))  # padded requests: empty segments
        aux = [fake_tap(ids, pos, L) for L in LAYERS]
        positions = pos if self.steps % 2 else pos[None].expand(3, -1)  # 1-D and MRoPE-style [3, T]
        self.hook(self.model, ids, positions, torch.tensor(qsl, dtype=torch.int32), aux)
        self.steps += 1

    def run(self):
        import torch

        # a profile/dummy run before any client request: must never be assigned
        self.forward([(torch.full((50,), 7, dtype=torch.long), torch.arange(50))])
        while True:
            while True:
                try:
                    self.active.append(self.q.get(timeout=0.005 if self.active else None))
                except queue.Empty:
                    break
            budget, segs, finished = MNBT, [], []
            for r in self.active:
                n = min(budget, len(r["ids"]) - r["done"])
                if n <= 0:
                    continue
                s = r["done"]
                segs.append((torch.tensor(r["ids"][s:s + n]), torch.arange(s, s + n)))
                r["done"] += n
                budget -= n
                if r["done"] == len(r["ids"]):
                    finished.append(r)
            if segs:
                self.forward(segs)
                if self.steps % 7 == 0:  # unrelated traffic: a garbage forward at position 0
                    self.forward([(torch.randint(0, 1000, (30,)), torch.arange(30))])
            for r in finished:
                self.active.remove(r)
                r["ev"].set()


def make_handler(engine, legacy):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/chat/completions":
                think = body.get("chat_template_kwargs", {}).get("enable_thinking")
                key = json.dumps([body["messages"], body.get("tools"), think])
                p = fake_tokens(key, 20, 300, "p")
                c = fake_tokens(key, 30, 900 if think else 400, "c")
                ch = {"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}
                out = {"choices": [ch], "usage": {"prompt_tokens": len(p), "completion_tokens": len(c)}}
                if body.get("return_token_ids") and not legacy:
                    out["prompt_token_ids"], ch["token_ids"] = p, c
                if body.get("logprobs"):
                    ch["logprobs"] = {"content": [{"token": f"token_id:{t}", "logprob": 0.0} for t in c]}
                return self.reply(out)
            if self.path == "/tokenize":
                think = body.get("chat_template_kwargs", {}).get("enable_thinking")
                key = json.dumps([body["messages"], body.get("tools"), think])
                p = fake_tokens(key, 20, 300, "p")
                return self.reply({"tokens": p, "count": len(p)})
            if self.path == "/v1/completions":
                assert body["max_tokens"] == 1 and body.get("cache_salt")
                engine.submit(list(body["prompt"])).wait()
                return self.reply({"choices": [{"index": 0, "text": "!", "finish_reason": "length"}]})
            self.reply({"error": "not found"}, 404)

    return H


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode})")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--work", default=os.path.expanduser("~/ai/data/drafter/test_tmp"))
    a = ap.parse_args()
    work = a.work
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    dump_dir = os.path.join(work, "tapdump")
    os.makedirs(dump_dir)
    os.environ["QWEN4_TAP_DUMP_DIR"] = dump_dir
    os.environ["QWEN4_TAP_DUMP_QUEUE"] = "2"
    sys.path.insert(0, os.path.join(ROOT, "patches", "tapdump"))
    import tapdump  # the real overlay module
    import torch

    engine = Engine(tapdump.hook)
    engine.start()
    results = {}
    for legacy in (False, True):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, legacy))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        tag = "legacy" if legacy else "ids"
        prompts = os.path.join(work, "prompts.jsonl")
        with open(os.path.expanduser("~/ai/data/drafter/prompts/train.jsonl")) as src, open(prompts, "w") as dst:
            for i, line in enumerate(src):
                if i >= 24:
                    break
                dst.write(line)
        gen = os.path.join(work, f"gen_{tag}.jsonl")
        gen_cmd = [sys.executable, os.path.join(TOOLS, "gen_data.py"), "--prompts", prompts, "--out", gen,
                   "--base", base, "--concurrency", "4", "--thinking", "both"]
        run(gen_cmd + ["--limit", "10"])
        r = run(gen_cmd)  # resume: only the remaining 14 prompts x 2 modes
        assert "20 already in" in r.stdout, "resume did not skip finished keys"
        recs = [json.loads(line) for line in open(gen)]
        assert len(recs) == 48 and len({r["key"] for r in recs}) == 48, len(recs)
        assert all(r["ids_mode"] == ("logprobs" if legacy else "return_token_ids") for r in recs)

        taps = os.path.join(work, f"taps_{tag}")
        dump_cmd = [VENV_PY, os.path.join(TOOLS, "dump_taps.py"), "--gen", gen, "--out", taps, "--dump-dir",
                    dump_dir, "--base", base, "--max-len", "1000", "--concurrency", "3", "--first-timeout", "20"]
        run(dump_cmd + ["--limit", "5"])
        run(dump_cmd)
        assert not os.path.exists(os.path.join(dump_dir, "ARMED"))
        files = sorted(f for f in os.listdir(taps) if f.endswith(".safetensors"))
        assert len(files) == 48, len(files)
        from safetensors import safe_open

        by_key = {r["key"]: r for r in recs}
        n_trunc = 0
        for f in files:
            with safe_open(os.path.join(taps, f), framework="pt") as fh:
                meta = fh.metadata()
                ids, hid = fh.get_tensor("input_ids"), fh.get_tensor("hidden_states")
            r = by_key[meta["key"]]
            want = (r["prompt_token_ids"] + r["completion_token_ids"])[:1000]
            assert ids.tolist() == want
            pos = torch.arange(len(want))
            exp = torch.cat([fake_tap(ids.long(), pos, L) for L in LAYERS], dim=-1)
            assert hid.dtype == torch.bfloat16 and torch.equal(hid, exp), f"tap mismatch in {f}"
            assert json.loads(meta["layers"]) == list(LAYERS) and meta["tap_mode"] == "mix"
            assert int(meta["prompt_len"]) == len(r["prompt_token_ids"])
            n_trunc += meta["truncated"] == "True"
        ds = os.path.join(work, f"ds_{tag}")
        run([VENV_PY, os.path.join(TOOLS, "build_dataset.py"), "--taps", taps, "--out", ds, "--max-len", "1000",
             "--check-finite", "--delete-src"])
        assert not [f for f in os.listdir(taps) if f.endswith(".safetensors")], "--delete-src left files"

        # the trainer's own loader + normalizer on our files
        from specforge.runtime.data_plane.feature_store import load_feature_file
        from specforge.training.canonical_data import normalize_sample

        ckpts = sorted(f for f in os.listdir(ds) if f.endswith(".ckpt"))
        assert len(ckpts) == 48
        for f in ckpts:
            raw = load_feature_file(os.path.join(ds, f))
            s = normalize_sample(raw, keys=("input_ids", "hidden_states", "loss_mask"), max_len=1000)
            r = by_key[f[: -len(".ckpt")].replace("_think", ":think").replace("_nothink", ":nothink")]
            pl = len(r["prompt_token_ids"])
            lm = s["loss_mask"][0]
            assert s["hidden_states"].shape == (1, lm.numel(), 5 * HIDDEN)
            assert lm[:pl].sum() == 0 and bool((lm[pl:] == 1).all())
        results[tag] = {"gen": len(recs), "dumped": len(files), "truncated_samples": n_trunc, "ckpt": len(ckpts)}
        srv.shutdown()
    results["engine_forwards"] = engine.steps
    print("PASS", json.dumps(results))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
