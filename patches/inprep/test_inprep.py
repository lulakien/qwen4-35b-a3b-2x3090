"""_ple_inputs_kernel vs the stock torch ops of Qwen4ExpModelState.prepare_inputs: bitwise, random batches and edges."""
import types, torch
from vllm.models.qwen4_exp.nvidia import model_state as M
dev = "cuda"; g = torch.Generator().manual_seed(0); bad = n = 0
for L in (1000, 262144):
    R = 8
    tokens = torch.randint(0, 150000, (R, L), dtype=torch.int32, device=dev)
    for it in range(300):
        nr = int(torch.randint(0, R + 1, (1,), generator=g)); npad = int(torch.randint(max(nr, 1), R + 1, (1,), generator=g))
        nct = torch.randint(0, L, (R,), generator=g).int()
        if it % 3 == 0: nct = torch.randint(0, 4, (R,), generator=g).int()
        idx = torch.randperm(R, generator=g)[:nr].to(torch.int32 if it % 2 else torch.int64).to(dev)
        qsl = torch.cumsum(torch.randint(0, 9, (npad + 1,), generator=g), 0).int().to(dev)
        st = types.SimpleNamespace(num_computed_tokens=types.SimpleNamespace(gpu=nct.to(dev)), all_token_ids=types.SimpleNamespace(gpu=tokens))
        ib = types.SimpleNamespace(num_reqs=nr, idx_mapping=idx)
        self = types.SimpleNamespace(ngram_context=torch.zeros((R, 2), dtype=torch.int32, device=dev), ngram_eos_token_id=151645,
                                     ngram_context_offsets=torch.arange(-2, 0, device=dev))
        c0 = M.Qwen4ExpModelState._prepare_ngram_context(self, ib, st).clone()
        q0 = torch.zeros(R + 1, dtype=torch.int32, device=dev); q0[:npad + 1].copy_(qsl); q0[npad + 1:].copy_(qsl[-1])
        c1 = torch.full((R, 2), -7, dtype=torch.int32, device=dev); q1 = torch.full((R + 1,), -7, dtype=torch.int32, device=dev)
        M._ple_inputs_kernel[(1 + R,)](qsl, q1, idx if nr else q0, st.num_computed_tokens.gpu, tokens, c1, nr, npad, tokens.stride(0), 151645,
                                       QN=R + 1, MAXR=R, CL=2, B=16, num_warps=1)
        n += 1; bad += not (torch.equal(c0, c1) and torch.equal(q0, q1))
print(f"{n} batches, mismatches {bad}")
from vllm.v1.attention.backends import inprep86 as I
assert I.ENABLED
bad = n = 0
types_ = (torch.int32, torch.bool, torch.int64, torch.int32)
for it in range(400):
    pairs, ref = [], []
    for k in range(int(torch.randint(1, 7, (1,), generator=g))):
        dt = types_[int(torch.randint(0, 4, (1,), generator=g))]; r, w = (int(torch.randint(1, 9, (1,), generator=g)) for _ in range(2))
        two = bool(torch.rand(1, generator=g) < .5)
        S = torch.randint(0, 2 if dt is torch.bool else 1 << 30, (r + 2, 40), device=dev).to(dt); D = torch.randint(0, 2, (r + 1, 23), device=dev).to(dt)
        o = int(torch.randint(0, 9, (1,), generator=g))
        src, dst = (S[1:1 + r, o:o + w], D[:r, o:o + w]) if two else (S[1, o:o + w * 3], D[0, :w * 3 if w * 3 < 23 else 23][:w * 3])
        if src.shape != dst.shape: src = src[..., :dst.shape[-1]]; dst = dst[..., :src.shape[-1]]
        E = D.clone(); R = E[:r, o:o + w] if two else E[0, :dst.shape[0]]; R.copy_(src)
        pairs.append((dst, src)); ref.append((D, E))
    I.copy_batch(pairs); n += 1; bad += not all(torch.equal(a, b) for a, b in ref)
print(f"copy_batch: {n} batches, mismatches {bad}")
import time
e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
a = [torch.zeros(3, dtype=torch.int32, device=dev) for _ in range(5)]; b = [x.clone() for x in a]
for nm, f in (("5 copy_", lambda: [x.copy_(y) for x, y in zip(a, b)]), ("copy_batch", lambda: I.copy_batch(list(zip(a, b))))):
    f(); torch.cuda.synchronize(); torch.cuda._sleep(100000000) if hasattr(torch.cuda, "_sleep") else None
    e0.record(); [f() for _ in range(50)]; e1.record(); torch.cuda.synchronize(); print(nm, f"{e0.elapsed_time(e1) * 20:.2f} us")
R, L = 8, 262144
tokens = torch.zeros((R, L), dtype=torch.int32, device=dev); nct = torch.full((R,), 500, dtype=torch.int32, device=dev); idx = torch.arange(1, dtype=torch.int32, device=dev)
st = types.SimpleNamespace(num_computed_tokens=types.SimpleNamespace(gpu=nct), all_token_ids=types.SimpleNamespace(gpu=tokens)); ib = types.SimpleNamespace(num_reqs=1, idx_mapping=idx)
self = types.SimpleNamespace(ngram_context=torch.zeros((R, 2), dtype=torch.int32, device=dev), ngram_eos_token_id=1, ngram_context_offsets=torch.arange(-2, 0, device=dev))
qsl, q0 = torch.zeros(2, dtype=torch.int32, device=dev), torch.zeros(R + 1, dtype=torch.int32, device=dev)
def stock(): q0[:2].copy_(qsl); q0[2:].copy_(qsl[-1]); M.Qwen4ExpModelState._prepare_ngram_context(self, ib, st)
def fused(): M._ple_inputs_kernel[(1 + R,)](qsl, q0, idx, nct, tokens, self.ngram_context, 1, 1, tokens.stride(0), 1, QN=R + 1, MAXR=R, CL=2, B=16, num_warps=1)
big = torch.randn(9000, 9000, device=dev)
for nm, f in (("stock ple inputs", stock), ("fused ple inputs", fused)):
    f(); torch.cuda.synchronize()
    for _ in range(4): big @ big  # keep the GPU busy so the launches queue up back to back
    e0.record(); [f() for _ in range(40)]; e1.record(); torch.cuda.synchronize(); print(nm, f"{e0.elapsed_time(e1) * 25:.2f} us")
