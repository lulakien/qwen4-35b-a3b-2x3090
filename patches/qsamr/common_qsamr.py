"""Shared inputs, launchers and the fp64 reference for the qsamr test/bench.

Geometry is one TP2 rank of Qwen4-35B-A3B: 8 query heads, 1 KV head, head_dim
256, page 16, compress ratio 4, 512 selected compressed blocks per row
(selection width 2051), bf16 paged KV cache [pages, 16, 1, 2*256] (key and
value are views of one buffer, token stride 512 elements), 16384-wide block
table (max_model_len 262144 / 16).

Selections come either from a captured server dump (capture/, --dump) or from
a synthetic indexer: per-row indexer queries follow an AR(1) walk (adjacent
query rows are correlated, like real hidden states), scores = q_r . k_b over
the row's visible compressed blocks plus a recency bonus, top-512. `rho`,
`local` and `local_w` set the overlap between adjacent rows; the bench prints
the resulting overlap statistics next to the captured ones.
"""

import math
import os

import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa as Q

NUM_Q_HEADS = 8
NUM_KV_HEADS = 1
HEAD_DIM = 256
PAGE = 16
COMPRESS = 4
BLOCK_TOPK = 512
WIDTH = BLOCK_TOPK * COMPRESS + COMPRESS - 1  # 2051
TABLE_WIDTH = 16384
SCALE = HEAD_DIM**-0.5
DEV = torch.device("cuda")
QSA86_PARAMS = (16, 4)  # qsa86 prefill split-K: BLOCK_N 16, 1 split, 4 warps


# ----------------------------------------------------------------- selections
def synth_selection(positions, seed=0, rho=0.97, local=2.0, local_w=64, dim=64,
                    order="sorted"):
    """[rows, 512] int32 compressed-block ids (-1 padded), indexer-like."""
    rows = positions.numel()
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    pos = positions.cpu()
    vis = ((pos + 1) // COMPRESS).clamp_min(0)
    vmax = int(vis.max())
    eps = torch.randn((rows, dim), generator=g)
    qi = torch.empty_like(eps)
    acc = torch.zeros(dim)
    s = math.sqrt(1 - rho * rho)
    for i in range(rows):
        acc = rho * acc + s * eps[i] if i else eps[i]
        qi[i] = acc
    ki = torch.randn((max(vmax, 1), dim), generator=g)
    qi, ki = qi.to(DEV), ki.to(DEV)
    out = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32, device=DEV)
    gperm = torch.Generator(device=DEV).manual_seed(seed + 2)
    blocks = torch.arange(max(vmax, 1), device=DEV)
    for i in range(0, rows, 256):
        j = min(i + 256, rows)
        v = vis[i:j].to(DEV)
        sc = (qi[i:j] @ ki.T) / math.sqrt(dim)
        dist = v[:, None] - 1 - blocks[None, :]
        sc = sc + local * torch.exp(-dist.clamp_min(0).float() / local_w)
        sc = sc.masked_fill(blocks[None, :] >= v[:, None], -float("inf"))
        k = min(BLOCK_TOPK, vmax)
        top = sc.topk(k, dim=1)
        ids = torch.where(top.values > -float("inf"), top.indices, -1).to(torch.int32)
        if order == "sorted":
            ids = torch.where(ids < 0, torch.iinfo(torch.int32).max, ids).sort(dim=1).values
            ids = torch.where(ids == torch.iinfo(torch.int32).max, -1, ids)
        elif order == "desc":
            ids = ids.sort(dim=1, descending=True).values
        elif order == "shuffle":
            perm = torch.rand(ids.shape, generator=gperm, device=DEV).argsort(dim=1)
            ids = ids.gather(1, perm)
            # valid entries first (as the indexer emits them)
            key = (ids < 0).to(torch.int64) * 2 + 0
            ids = ids.gather(1, key.argsort(dim=1, stable=True))
        out[i:j, :k] = ids
    return out


def overlap_stats(indices, positions, rows_per_block=8):
    """Adjacent-row Jaccard overlap and union size per block (in tokens)."""
    pos = positions
    vis = ((pos + 1) // COMPRESS).clamp_min(0)
    n = indices.shape[0]
    exp = vis.clamp_max(BLOCK_TOPK)
    cols = torch.arange(indices.shape[1], device=indices.device)
    ids = torch.where(cols[None, :] < exp[:, None], indices.long(), -1)
    vmax = int(vis.max()) + 1
    res = {}
    # per row-block union size (blocks), streamed in chunks
    unions, sel = [], []
    adj = []
    for i in range(0, n, 1024):
        j = min(i + 1024, n)
        bm = torch.zeros((j - i, vmax + 1), dtype=torch.bool, device=indices.device)
        sub = ids[i:j]
        bm.scatter_(1, torch.where(sub < 0, vmax, sub), True)
        bm[:, vmax] = False
        sel.append(bm.sum(1))
        a = (bm[1:] & bm[:-1]).sum(1).float()
        u = (bm[1:] | bm[:-1]).sum(1).float().clamp_min(1)
        adj.append(a / u)
        for b in range(0, j - i, rows_per_block):
            unions.append(bm[b : b + rows_per_block].any(0).sum())
    sel = torch.cat(sel).float()
    unions = torch.stack(unions).float()
    res["sel_blocks_mean"] = float(sel.mean())
    res["adj_jaccard_mean"] = float(torch.cat(adj).mean())
    res[f"union{rows_per_block}_blocks_mean"] = float(unions.mean())
    res[f"union{rows_per_block}_over_sel"] = float(unions.mean() / sel.mean().clamp_min(1))
    return res


# --------------------------------------------------------------------- inputs
def build(rows, ctx, seed=0, sel="synth", order="sorted", qscale=1.0, requests=1, **kw):
    """One prefill call: `rows` query rows ending at context `ctx` (one
    request), or `requests` requests of rows//requests rows each."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    per = rows // requests
    lens = [per] * (requests - 1) + [rows - per * (requests - 1)]
    pages_per_req = [math.ceil(ctx / PAGE) for _ in lens]
    total_pages = sum(pages_per_req) + 8
    kv = torch.randn((total_pages, NUM_KV_HEADS, PAGE, 2 * HEAD_DIM), generator=g,
                     device=DEV, dtype=torch.bfloat16)
    k_cache, v_cache = kv.transpose(1, 2).split(HEAD_DIM, dim=-1)
    perm = torch.randperm(total_pages, generator=g, device=DEV).to(torch.int32)
    block_table = torch.zeros((requests, TABLE_WIDTH), dtype=torch.int32, device=DEV)
    off = 0
    pos_l, req_l = [], []
    for rq, (n, npg) in enumerate(zip(lens, pages_per_req)):
        block_table[rq, :npg] = perm[off : off + npg]
        off += npg
        c = ctx - 37 * rq if requests > 1 else ctx  # different lengths per request
        pos_l.append(torch.arange(c - n, c, dtype=torch.int64, device=DEV))
        req_l.append(torch.full((n,), rq, dtype=torch.int32, device=DEV))
    positions = torch.cat(pos_l)
    token_to_req = torch.cat(req_l)
    if sel == "random":
        kw = dict(rho=0.0, local=0.0)
    indices = torch.cat([
        synth_selection(p, seed=seed + 10 * i, order=order, **kw)
        for i, p in enumerate(pos_l)
    ])
    q = (torch.randn((rows, NUM_Q_HEADS, HEAD_DIM), generator=g, device=DEV) * qscale
         ).to(torch.bfloat16)
    gate = torch.randn((rows, NUM_Q_HEADS, HEAD_DIM), generator=g, device=DEV,
                       dtype=torch.bfloat16)
    return dict(rows=rows, ctx=ctx, k_cache=k_cache, v_cache=v_cache, indices=indices,
                block_table=block_table, token_to_req=token_to_req, positions=positions,
                q=q, gate=gate, out=torch.empty_like(q), kv=kv)


def load_dump(path, rows=None):
    """A captured prefill call (capture/qsa.py): rank-0 q/gate/indices/positions
    plus the request's K/V pages re-packed with an identity block table."""
    d = torch.load(path, map_location=DEV, weights_only=True)
    kv = d["kv"]  # [pages, 1, 16, 512]
    k_cache, v_cache = kv.transpose(1, 2).split(HEAD_DIM, dim=-1)
    n = d["q"].shape[0] if rows is None else min(rows, d["q"].shape[0])
    sl = slice(d["q"].shape[0] - n, d["q"].shape[0])
    q = d["q"][sl].contiguous()
    return dict(rows=n, ctx=int(d["positions"][-1]) + 1, k_cache=k_cache, v_cache=v_cache,
                indices=d["indices"][sl].contiguous(), block_table=d["block_table"],
                token_to_req=d["token_to_req"][sl].contiguous(),
                positions=d["positions"][sl].contiguous(), q=q,
                gate=d["gate"][sl].contiguous(), out=torch.empty_like(q), kv=kv,
                name=os.path.basename(path))


# ------------------------------------------------------------------ launchers
def run_stock(t, block_n=QSA86_PARAMS[0], warps=QSA86_PARAMS[1]):
    """The qsa86 prefill launch (split-K kernel, 1 split) at an explicit config."""
    q, k, v = t["q"], t["k_cache"], t["v_cache"]
    rows = q.shape[0]
    out, gate = t["out"], t["gate"]
    Q._qsa_sparse_paged_gqa_splitk_kernel[(rows, NUM_KV_HEADS, 1)](
        q, k, v, t["indices"], t["positions"], t["block_table"], t["token_to_req"],
        out, out, out, SCALE, 1.0, gate,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), t["indices"].stride(0),
        t["positions"].stride(0), t["block_table"].stride(0), out.stride(0), out.stride(1),
        gate.stride(0), gate.stride(1), rows, k.shape[0], t["block_table"].shape[0],
        TOPK=WIDTH, BLOCK_TOPK=BLOCK_TOPK, COMPRESS_RATIO=COMPRESS, PAGE_SIZE=PAGE,
        PAGE_TABLE_WIDTH=t["block_table"].shape[1], GROUP_SIZE=NUM_Q_HEADS // NUM_KV_HEADS,
        HEAD_DIM=HEAD_DIM, NUM_QUERY_HEADS=NUM_Q_HEADS, NUM_SPLITS=1,
        NUM_TILES=-(-WIDTH // block_n), BLOCK_M=NUM_Q_HEADS // NUM_KV_HEADS,
        BLOCK_N=block_n, PHYSICAL_BLOCK_STRIDE=0, num_warps=warps, num_stages=2,
        launch_pdl=False,
    )
    return out


def mr_params(spec):
    """"block_rows/block_n/warps/stages/num_dv" -> qsa._QsamrParams (min_rows 0)."""
    v = [int(x) for x in spec.split("/")]
    return Q._QsamrParams(0, *v, *([] if len(v) > 5 else [Q._QSAMR_DEFAULTS.fallback_pct]))


def run_mr(t, params=None):
    """The multi-row path (prep + attention) at a spec string / params / defaults."""
    if isinstance(params, str):
        params = mr_params(params)
    return Q._qsa_sparse_paged_multirow(
        t["q"], t["k_cache"], t["v_cache"], t["indices"], t["block_table"],
        t["token_to_req"], t["out"], t["gate"], SCALE, 1.0, t["positions"], COMPRESS,
        params=params,
    )


def run_wrapper(t, prefill=True):
    return Q.qsa_sparse_paged_attention(
        t["q"], t["k_cache"], t["v_cache"], t["indices"], t["block_table"],
        t["token_to_req"], prefill, t["out"], output_gate=t["gate"],
        positions=t["positions"], compress_ratio=COMPRESS,
    )


# ------------------------------------------------------------------ reference
def ref_fp64(t, chunk=16):
    """Exact fp64 attention of every row over the stock token list (selected
    blocks' tokens + open-group tail, page/table validity as in the kernel),
    gated in fp64. Returns [rows, heads, dim] float64."""
    q, gate = t["q"], t["gate"]
    rows = q.shape[0]
    bt = t["block_table"]
    kv = t["kv"]  # [pages, 1, 16, 512]
    pos = t["positions"]
    req = t["token_to_req"].long()
    seq = (pos + 1).clamp_min(0)
    vis = seq // COMPRESS
    exp = vis.clamp_max(BLOCK_TOPK)
    tail0 = vis * COMPRESS
    cols = torch.arange(WIDTH, device=DEV)
    out = torch.empty((rows, NUM_Q_HEADS, HEAD_DIM), dtype=torch.float64, device=DEV)
    for i in range(0, rows, chunk):
        j = min(i + chunk, rows)
        c = cols[None, :]
        ex = exp[i:j, None] * COMPRESS
        blk = t["indices"][i:j].long().gather(
            1, (c // COMPRESS).clamp_max(BLOCK_TOPK - 1).expand(j - i, -1))
        tok = torch.where(c < ex, blk * COMPRESS + c % COMPRESS, tail0[i:j, None] + c - ex)
        valid = ((c < ex) & (blk >= 0)) | ((c >= ex) & (c - ex < (seq - tail0)[i:j, None]))
        page = tok.clamp_min(0) // PAGE
        valid &= page < bt.shape[1]
        phys = bt[req[i:j, None], page.clamp_max(bt.shape[1] - 1)].long()
        valid &= (phys >= 0) & (phys < kv.shape[0])
        rows_kv = kv[phys.clamp_min(0), 0, tok.clamp_min(0) % PAGE]  # [n, W, 512]
        kk = rows_kv[..., :HEAD_DIM].double()
        vv = rows_kv[..., HEAD_DIM:].double()
        s = torch.einsum("nhd,nwd->nhw", q[i:j].double(), kk) * SCALE
        s = s.masked_fill(~valid[:, None, :], -float("inf"))
        mx = s.amax(-1, keepdim=True)
        mx = torch.where(torch.isfinite(mx), mx, 0.0)
        p = torch.exp(s - mx)
        den = p.sum(-1, keepdim=True)
        o = torch.einsum("nhw,nwd->nhd", p, vv) / den.clamp_min(1e-300)
        o = torch.where(den > 0, o, 0.0)
        out[i:j] = o * torch.sigmoid(gate[i:j].double())
    return out


def err(a, ref):
    d = (a.double() - ref).abs()
    return {"max_abs": float(d.max()), "rms": float(d.pow(2).mean().sqrt()),
            "ref_rms": float(ref.pow(2).mean().sqrt())}
