#!/usr/bin/env python3
"""Probe the ops whose *shape* changes at the 8->10 token boundary the
end-to-end sweep found (prompt_len 8 bitwise stable, 10+ not).

Candidates: the lm_head GEMM (`compute_prompt_logprobs_with_chunking` calls
`logits_fn(hidden[0:1024])`, so a short prompt gives M = prompt_len), the
Marlin MoE at M<16, and QSA sparse attention at rows=8/10.

  python3 lmhead_probe.py            # default: no CUBLAS_WORKSPACE_CONFIG
Set CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment for the A/B.
"""

import json
import os
import sys

import torch

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
torch.manual_seed(0)
ITERS = 20

print(json.dumps({"cublas_ws": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                  "free_MB": round(torch.cuda.mem_get_info()[0] / 2**20)}), flush=True)


def rep(name, fn):
    fn()
    torch.cuda.synchronize()
    outs = [fn().clone() for _ in range(ITERS)]
    torch.cuda.synchronize()
    eq = all(torch.equal(outs[0], o) for o in outs[1:])
    md = max((outs[0].float() - o.float()).abs().max().item() for o in outs[1:])
    nd = sum(int((outs[0] != o).sum()) for o in outs[1:])
    print(json.dumps({"op": name, "equal": bool(eq), "maxdiff": float(md),
                      "ndiff": int(nd)}), flush=True)


# ---- lm_head: bf16 [M, 2048] x [124160, 2048] (per-rank TP2 vocab) ----------
V, H = 124160, 2048
w = torch.randn(V, H, device=dev, dtype=torch.bfloat16)  # 508 MB
for M in (8, 9, 10, 16, 64, 1024):
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    rep(f"lm_head_M{M}", lambda x=x: torch.nn.functional.linear(x, w))
del w
torch.cuda.empty_cache()

# ---- softmax over the gathered vocab (248320) -------------------------------
for M in (8, 10):
    lg = torch.randn(M, 2 * V, device=dev, dtype=torch.float32)
    rep(f"log_softmax_M{M}", lambda lg=lg: torch.log_softmax(lg, dim=-1))

# ---- Marlin MoE at the small-M boundary ------------------------------------
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.scalar_type import scalar_types

E, topk, K, N = 256, 8, 2048, 512
q1 = torch.randint(0, 2**31 - 1, (E, K // 16, N * 2 * 16 // 8), device=dev,
                   dtype=torch.int32)
q2 = torch.randint(0, 2**31 - 1, (E, N // 16, K * 16 // 8), device=dev,
                   dtype=torch.int32)
s1 = torch.rand(E, K // 32, N * 2, device=dev, dtype=torch.bfloat16) + 1e-3
s2 = torch.rand(E, N // 32, K, device=dev, dtype=torch.bfloat16) + 1e-3
for M in (8, 9, 10, 16):
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)
    wts = torch.rand(M, topk, device=dev, dtype=torch.float32)
    wts = wts / wts.sum(-1, keepdim=True)
    rep(f"marlin_moe_M{M}", lambda x=x, ids=ids, wts=wts: fused_marlin_moe(
        hidden_states=x, w1=q1, w2=q2, bias1=None, bias2=None, w1_scale=s1,
        w2_scale=s2, topk_weights=wts, topk_ids=ids,
        quant_type_id=scalar_types.uint4b8.id, global_num_experts=E,
        activation=MoEActivation.SILU))

# ---- QSA sparse attention at rows=8 / 10 -----------------------------------
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q

npages, page = 512, 16
hdim, nkv, nq = 256, 2, 16
kc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
vc = torch.randn(npages, page, nkv, hdim, device=dev, dtype=torch.bfloat16)
page_table = (torch.arange(2048, device=dev, dtype=torch.int32) % npages).view(1, -1)
for R in (8, 10, 16):
    qq = torch.randn(R, nq, hdim, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(R, nq, hdim, device=dev, dtype=torch.bfloat16)
    bi = torch.randperm(npages, device=dev)[:512].to(torch.int32).view(1, -1)
    bi = bi.expand(R, -1).contiguous()
    pos = torch.arange(8, 8 + R, device=dev, dtype=torch.int64)
    t2r = torch.zeros(R, device=dev, dtype=torch.int32)
    rep(f"qsa_attn_rows{R}", lambda qq=qq, gate=gate, bi=bi, pos=pos, t2r=t2r: (
        Q.qsa_sparse_paged_attention(qq, kc, vc, bi, page_table, t2r, True,
                                     output_gate=gate, positions=pos,
                                     compress_ratio=4)))

# ---- same GEMM under cuda graph replay, as the engine sees it --------------
x8 = torch.randn(10, H, device=dev, dtype=torch.bfloat16)
w2 = torch.randn(2560, H, device=dev, dtype=torch.bfloat16)
g = torch.cuda.CUDAGraph()
out = torch.empty(10, 2560, device=dev, dtype=torch.bfloat16)
for _ in range(3):
    torch.mm(x8, w2.t(), out=out)
torch.cuda.synchronize()
with torch.cuda.graph(g):
    torch.mm(x8, w2.t(), out=out)
vals = []
for _ in range(10):
    g.replay()
    torch.cuda.synchronize()
    vals.append(out.clone())
print(json.dumps({"op": "graph_replay_mm_M10",
                  "equal": all(torch.equal(vals[0], v) for v in vals[1:])}))
