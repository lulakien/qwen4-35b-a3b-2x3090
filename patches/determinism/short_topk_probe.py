#!/usr/bin/env python3
"""The short-prompt regime the engine actually runs: `block_topk = 512` but the
logits row is only `cdiv(max_seq_len, compress_ratio)` wide, i.e. k > width.
Check whether persistent_topk / the prefill indexer are stable there.
"""

import json

import torch
import vllm._custom_ops  # noqa: F401  (loads _C, registers torch.ops._C.*)

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
torch.manual_seed(0)
ITERS = 20


def rep(name, fn):
    fn()
    torch.cuda.synchronize()
    outs = [fn().clone() for _ in range(ITERS)]
    torch.cuda.synchronize()
    eq = all(torch.equal(outs[0], o) for o in outs[1:])
    srt = [torch.sort(o, dim=-1).values for o in outs]
    eqs = all(torch.equal(srt[0], s) for s in srt[1:])
    nd = sum(int((outs[0] != o).sum()) for o in outs[1:])
    print(json.dumps({"op": name, "equal": bool(eq), "sorted_equal": bool(eqs),
                      "ndiff": int(nd), "first": outs[0][0, :6].tolist()}),
          flush=True)


ws = torch.empty(1024 * 1024, dtype=torch.uint8, device=dev)
for rows, width in ((8, 2), (10, 3), (12, 3), (16, 4), (28, 7)):
    logits = torch.randn(rows, width, device=dev, dtype=torch.float32)
    vis = torch.full((rows,), 1, device=dev, dtype=torch.int32)
    bi = torch.empty(rows, 512, device=dev, dtype=torch.int32)

    def fn(logits=logits, vis=vis, bi=bi, width=width):
        bi.fill_(-1)
        torch.ops._C.persistent_topk(logits, vis, bi, ws, 512, width)
        return bi

    rep(f"persistent_topk_rows{rows}_w{width}_k512", fn)

# the real prefill indexer at these lengths (tiny page table, 1 visible block)
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as QI

for T in (8, 12, 28):
    ikc = torch.randn(4, 16, 1, 128, device=dev, dtype=torch.bfloat16)
    page_table = torch.arange(4, device=dev, dtype=torch.int32).view(1, -1)
    q = torch.randn(T, 4, 128, device=dev, dtype=torch.bfloat16)
    qsl = torch.tensor([0, T], device=dev, dtype=torch.int32)
    vis = torch.full((T,), 1, device=dev, dtype=torch.int32)
    bi = torch.empty(T, 512, device=dev, dtype=torch.int32)

    def fn(q=q, ikc=ikc, page_table=page_table, qsl=qsl, vis=vis, bi=bi, T=T):
        QI.qsa_select_paged_prefill(
            q, ikc, page_table, qsl, vis, token_topk=2048, compress_ratio=4,
            max_query_len=T, block_indices=bi, max_seq_len=T,
            topk_backend="auto")
        return bi

    rep(f"qsa_indexer_prefill_T{T}", fn)
