"""[headscreen] CPU: which requests may use the screened head, and the batch rule, against the real vLLM classes."""
import os, sys, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headscreen as H
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

P = lambda stop=(), **k: (lambda p: (p._all_stop_token_ids.update(stop), p)[1])(SamplingParams(**k))
eos = (248046, 248044)
cases = [  # name, params, expected k
    ("greedy", P(temperature=0.0), 1),
    ("greedy, min_tokens", P(eos, temperature=0.0, min_tokens=5), 3),
    ("server defaults (omp)", P(temperature=1.0, top_p=0.95, top_k=20), 20),
    ("omp with its own temperature", P(temperature=0.3, top_p=0.95, top_k=20), 20),
    ("min_tokens", P(eos, temperature=1.0, top_k=20, min_tokens=9), 22),
    ("min_p", P(temperature=1.0, top_k=20, min_p=0.05), 20),
    ("seed", P(temperature=1.0, top_k=20, seed=3), 20),
    ("too many stop ids", P(range(5), temperature=1.0, top_k=20, min_tokens=9), 0),
    ("no top_k", P(temperature=1.0, top_p=0.95, top_k=-1), 0),
    ("top_k 0", P(temperature=1.0, top_k=0), 0),
    ("top_k 40", P(temperature=1.0, top_k=40), 0),
    ("logprobs", P(temperature=0.0, logprobs=1), 0),
    ("logprobs 0", P(temperature=0.0, logprobs=0), 0),
    ("presence", P(temperature=0.0, presence_penalty=1.5), 0),
    ("frequency", P(temperature=1.0, top_k=20, frequency_penalty=0.1), 0),
    ("repetition", P(temperature=1.0, top_k=20, repetition_penalty=1.05), 0),
    ("logit_bias", P(temperature=0.0, logit_bias={5: 1.0}), 0),
    ("allowed ids", P(temperature=0.0, allowed_token_ids=[1, 2]), 0),
    ("structured", P(temperature=0.0, structured_outputs=StructuredOutputsParams(json={"type": "object"})), 0),
    ("bad words", P(temperature=0.0, bad_words=["x"]), 0),
    ("thinking budget", P(temperature=0.0, thinking_token_budget=10), 0),
    ("watermarking flag on a plain server", P(temperature=0.0, watermarking=True), 1),
    ("unknown extra arg", P(temperature=0.0, extra_args={"my_processor": 1}), 0),
]
bad = [(n, H._covered_k(p), w) for n, p, w in cases if H._covered_k(p) != w]
print(len(cases), "request types,", "PASS" if not bad else f"FAIL {bad}")

# batch rule: one uncovered request sends the whole batch to the full head; the flag never outlives a call
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.sampler import Sampler
seen = []
GPUModelRunner.sample = lambda self, h, b, g: seen.append(H._Ctx.k)
H.install()
N = 8
H._Ctx.k_req = types.SimpleNamespace(np=np.zeros(N, dtype=np.int32), gpu=torch.zeros(N, dtype=torch.int32))
smp = Sampler.__new__(Sampler)
smp.logits_processors, smp.compute_nans, smp.return_sampling_mask = [0, 0, 0], False, False
rs = types.SimpleNamespace(fly_window_size=0, enable_adaptive_verification=False, watermark_key=None)
runner = types.SimpleNamespace(sampler=smp, rejection_sampler=rs, batch_sharder=None, masked_token_ids=None)
for i, (_, p, _) in enumerate([cases[0], cases[2], cases[11], cases[18]]):
    H._Ctx.k_req.np[i] = H._covered_k(p)
H._Ctx.k_req.gpu.copy_(torch.from_numpy(H._Ctx.k_req.np))


def run(reqs, rows, grammar=None, **over):
    b = types.SimpleNamespace(idx_mapping_np=np.array(reqs, dtype=np.int64), expanded_idx_mapping=torch.tensor([q for q, n in zip(reqs, rows) for _ in range(n)], dtype=torch.long))
    old = {k: getattr(runner, k) for k in over}
    for k, v in over.items():
        setattr(runner, k, v)
    GPUModelRunner.sample(runner, None, b, grammar)
    for k, v in old.items():
        setattr(runner, k, v)
    assert H._Ctx.k is None
    return None if seen[-1] is None else seen[-1].tolist()


wm = Sampler.__new__(type("W", (Sampler,), {}))
wm.__dict__.update(smp.__dict__)
G = lambda *ids: types.SimpleNamespace(structured_output_request_ids=list(ids))
checks = [
    ("covered, 8 + 6 rows", run([0, 1], [8, 6]), [1] * 8 + [20] * 6),
    ("covered, 4 + 1 rows", run([1, 0], [4, 1]), [20] * 4 + [1]),
    ("with a logprobs request", run([0, 2, 1], [8, 8, 8]), None),
    ("with a structured request", run([3, 1], [8, 8], G("a")), None),
    ("grammar output for a covered request", run([0], [8], G("a")), None),
    ("empty grammar output", run([0], [2], G()), [1, 1]),
    ("masked ids", run([0], [8], masked_token_ids=torch.zeros(1)), None),
    ("adaptive verification", run([0], [8], rejection_sampler=types.SimpleNamespace(fly_window_size=0, enable_adaptive_verification=True, watermark_key=None)), None),
    ("watermark sampler", run([0], [8], sampler=wm), None),
    ("no requests", run([], []), None),
]
bad = [c for c in checks if c[1] != c[2]]
print(len(checks), "batches,", "PASS" if not bad else f"FAIL {bad}")
