#!/usr/bin/env python3
"""Does persistent_topk's varying output *order* change QSA attention values,
and does sorting the ids make the whole indexer+attention chain bitwise stable?

Run inside the image (GPU1).
"""
import time

import torch

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
torch.manual_seed(0)


def bench(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


from vllm.models.qwen4_exp.nvidia.ops import qsa as Q
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as QI

npages, page, maxlen_pages = 512, 16, 2048
hdim, ihdim, ih = 256, 128, 4
nkv, nq = 2, 16
kc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
vc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
page_table = (torch.arange(maxlen_pages, device=dev, dtype=torch.int32)
              % npages).view(1, -1)

# ---- (a) same id set, two orders, decode split-K and prefill single-pass ----
ids = torch.randperm(npages, device=dev)[:512].to(torch.int32).view(1, -1)
perm = torch.randperm(512, device=dev)
ids_perm = ids[:, perm]


def attn(ids_row, rows, gate, q, pos, t2r, prefill):
    bi = ids_row.expand(rows, -1).contiguous()
    return Q.qsa_sparse_paged_attention(
        q, kc, vc, bi, page_table, t2r, prefill, output_gate=gate,
        positions=pos, compress_ratio=4,
    )


for prefill in (False, True):
    rows = 1024 if prefill else 2
    q = torch.randn(rows, nq, hdim, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, nq, hdim, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(512, 512 + rows, device=dev, dtype=torch.int64)
    t2r = torch.zeros(rows, device=dev, dtype=torch.int32)
    o1 = attn(ids, rows, gate, q, pos, t2r, prefill)
    o2 = attn(ids_perm, rows, gate, q, pos, t2r, prefill)
    md = (o1.float() - o2.float()).abs().max().item()
    nd = int((o1 != o2).sum())
    print(f"id-order sensitivity prefill={prefill}: equal={torch.equal(o1, o2)} "
          f"maxdiff={md:.3e} ndiff={nd}/{o1.numel()}", flush=True)

# ---- (b) cost of sorting block_indices after topk ----
for rows in (2, 1024, 4096):
    bi = torch.randperm(npages, device=dev)[:512].to(torch.int32).view(1, -1).expand(rows, -1).contiguous()
    print(f"sort cost rows={rows}: {bench(lambda: bi.sort(dim=-1)):.4f} ms",
          flush=True)

# ---- (c) full chain: topk -> sort -> attention, 5 repeats ----
logits = torch.randn(2, 32768, device=dev, dtype=torch.float32)
vis = torch.full((2,), 2048, device=dev, dtype=torch.int32)
ws = torch.empty(1024 * 1024, dtype=torch.uint8, device=dev)
q2 = torch.randn(2, nq, hdim, device=dev, dtype=torch.bfloat16)
gate2 = torch.randn(2, nq, hdim, device=dev, dtype=torch.bfloat16)
pos2 = torch.tensor([512, 513], device=dev, dtype=torch.int64)
t2r2 = torch.zeros(2, device=dev, dtype=torch.int32)

raw, srt = [], []
for _ in range(6):
    bi = torch.empty(2, 512, device=dev, dtype=torch.int32)
    torch.ops._C.persistent_topk(logits, vis, bi, ws, 512, logits.shape[1])
    raw.append(Q.qsa_sparse_paged_attention(q2, kc, vc, bi, page_table, t2r2,
                                            False, output_gate=gate2,
                                            positions=pos2, compress_ratio=4).clone())
    bi_s = bi.sort(dim=-1).values
    srt.append(Q.qsa_sparse_paged_attention(q2, kc, vc, bi_s, page_table, t2r2,
                                            False, output_gate=gate2,
                                            positions=pos2, compress_ratio=4).clone())
print("chain raw  : equal=", all(torch.equal(raw[0], x) for x in raw[1:]),
      "maxdiff=", max((raw[0].float() - x.float()).abs().max().item() for x in raw[1:]),
      flush=True)
print("chain sorted: equal=", all(torch.equal(srt[0], x) for x in srt[1:]),
      "maxdiff=", max((srt[0].float() - x.float()).abs().max().item() for x in srt[1:]),
      flush=True)
