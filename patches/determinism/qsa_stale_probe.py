#!/usr/bin/env python3
"""Does the QSA prefill path read KV-cache rows this request never wrote?

The compressed QSA cache packs 4 tokens per row and 16 rows per page, so a
28-token prompt writes 7 of a page's 16 rows. If the score/attention kernels
touch the other 9 rows, the result depends on whatever the previous request
left there -- i.e. on KV-block allocation, which changes between otherwise
identical requests. Test: identical valid rows, different *stale* rows.
"""

import json

import torch
import vllm._custom_ops  # noqa: F401

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
torch.manual_seed(0)

npages, page, hdim, nkv, nq = 8, 16, 256, 2, 16
IH, IHD = 4, 128
T = 28


def mk(seed):
    kc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16) * seed
    vc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16) * seed
    return kc, vc


def with_valid_rows(kc, vc, seed):
    """Write the same valid *token slots* (0..T-1) in both: page 0 rows 0..15
    and page 1 rows 0..T-1-16. Index space is token slots (page = 16 tokens)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rk = torch.randn(T, nkv, hdim, generator=g).to(torch.bfloat16).cuda()
    rv = torch.randn(T, nkv, hdim, generator=g).to(torch.bfloat16).cuda()
    kc.view(-1, page, nkv, hdim)[0, :page] = rk[:page]
    vc.view(-1, page, nkv, hdim)[0, :page] = rv[:page]
    kc.view(-1, page, nkv, hdim)[1, : T - page] = rk[page:T]
    vc.view(-1, page, nkv, hdim)[1, : T - page] = rv[page:T]
    return kc, vc


from vllm.models.qwen4_exp.nvidia.ops import qsa as Q
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as QI

pt = torch.arange(npages, device=dev, dtype=torch.int32).view(1, -1)

# ---- 1. sparse attention: same valid rows, different stale rows -------------
q = torch.randn(T, nq, hdim, device=dev, dtype=torch.bfloat16)
gate = torch.randn(T, nq, hdim, device=dev, dtype=torch.bfloat16)
pos = torch.arange(T, device=dev, dtype=torch.int64)
t2r = torch.zeros(T, device=dev, dtype=torch.int32)
bi = torch.full((T, 512), -1, device=dev, dtype=torch.int32)
bi[:, 0] = 0
out = []
for seed in (1.0, 3.0):
    kc, vc = mk(seed)
    kc, vc = with_valid_rows(kc, vc, 7)
    out.append(Q.qsa_sparse_paged_attention(
        q, kc, vc, bi, pt, t2r, True, output_gate=gate, positions=pos,
        compress_ratio=4).clone())
print(json.dumps({
    "op": "qsa_attn_prefill_T28_stale_pages",
    "equal": bool(torch.equal(out[0], out[1])),
    "maxdiff": float((out[0].float() - out[1].float()).abs().max()),
    "ndiff": int((out[0] != out[1]).sum()),
    "numel": out[0].numel()}), flush=True)

# ---- 2. indexer score: same valid rows, different stale rows ----------------
ikc = [None, None]
for i, seed in enumerate((1.0, 3.0)):
    x = torch.randn(npages, page, 1, IHD, device=dev, dtype=torch.bfloat16) * seed
    g = torch.Generator(device="cpu").manual_seed(11)
    x.view(-1, page, 1, IHD)[0, :page] = torch.randn(page, 1, IHD, generator=g).to(torch.bfloat16).cuda()
    x.view(-1, page, 1, IHD)[1, : T - page] = torch.randn(T - page, 1, IHD, generator=g).to(torch.bfloat16).cuda()
    ikc[i] = x
bi2 = torch.full((T, 512), -1, device=dev, dtype=torch.int32)
qsl = torch.tensor([0, T], device=dev, dtype=torch.int32)
vis = torch.full((T,), 1, device=dev, dtype=torch.int32)
sel = []
for i in range(2):
    QI.qsa_select_paged_prefill(
        q[:, :IH, :IHD].contiguous(), ikc[i], pt, qsl, vis, token_topk=2048,
        compress_ratio=4, max_query_len=T, block_indices=bi2, max_seq_len=T,
        topk_backend="auto")
    sel.append(bi2.clone())
print(json.dumps({
    "op": "qsa_indexer_prefill_T28_stale_pages",
    "equal": bool(torch.equal(sel[0], sel[1])),
    "ndiff": int((sel[0] != sel[1]).sum())}), flush=True)
