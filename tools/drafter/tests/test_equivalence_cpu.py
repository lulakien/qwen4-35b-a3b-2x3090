#!/usr/bin/env python3
"""Does SpecForge's DFlash2DraftModel, loaded from our converted checkpoint, compute what vLLM serves?

Reference = an independent pure-torch transcription of the vLLM serving path in the pinned image
(model_executor/models/qwen3_dflash.py + qwen3_dflash2.py, CPU branches of _grouped_conv / _score_edges),
reading the ORIGINAL serving checkpoint by its serving names:

  context  ctx = fc(cat(taps[0:A])); n = RMSNorm(ctx, hidden_norm); per layer K = RoPE(k_norm(k_proj(n))),
           V = v_proj(n) at positions 0..A-1 (no input_layernorm, no conv on the context)
  block    ids [x_A, MASK x7] at positions A..A+7; per layer: input_layernorm (fused residual add),
           attention_conv.prepare -> attention (block queries over context + causal block keys, sliding
           window 2048) -> attention_conv.finish -> post_attention_layernorm -> mlp_conv.prepare -> MLP
           -> mlp_conv.finish; final norm(h + residual)
  selector unary top-16 of lm_head(h); edges <A(pred) * H(h), B(cand)> with pred = anchor for slot 0

SpecForge side: the canonical checkpoint written by convert_dflash2.py import, built with
specforge.modeling.build_draft_model, blocks built by the trainer's own prepare_blocks() with explicit anchors.
Everything in fp32 on CPU; random taps (the drafter's weights are real). Compares final hidden states, unary
top-16 ids and selector scores, for a short context and one longer than the 2048 sliding window.

usage: ~/ai/drafter-env/.venv/bin/python tools/drafter/tests/test_equivalence_cpu.py \
           [--canonical ~/ai/data/drafter/ckpt/rt/canonical] [--serving ~/ai/models/qwen4-35b-a3b-dflash2]
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

HOME = os.path.expanduser("~")
sys.path.insert(0, f"{HOME}/ai/drafter-env/SpecForge")


def rms(x, w, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def rope(x, pos, theta, head_dim):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    ang = pos.double()[:, None] * inv[None, :]
    cos, sin = ang.cos().float(), ang.sin().float()
    x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2:]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)  # neox style


def grouped_conv(h, delta, base, block_size, group_size):  # vLLM _grouped_conv CPU branch
    taps = base.shape[0]
    g = h.shape[-1] // group_size
    blocks = h.unflatten(-1, (g, group_size))
    coeff = base.view(1, taps, g, group_size) + delta.unsqueeze(-1)
    out = coeff[:, 0] * blocks
    position = torch.arange(h.shape[0]) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        out = out + coeff[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return out.flatten(-2)


class _LazyFloat:
    def __init__(self, f):
        self.f = f

    def __getitem__(self, k):
        return self.f.get_tensor(k).float()


def chunked_logits(h, head_bf16, chunk=32768):
    return torch.cat([F.linear(h, head_bf16[i:i + chunk].float()) for i in range(0, head_bf16.shape[0], chunk)], -1)


class _Embed(torch.nn.Module):
    """Row lookup in the bf16 target table, upcast: avoids a 2 GB fp32 copy of the bound embedding."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, ids):
        return self.table[ids].float()


class VllmReference:
    def __init__(self, serving_dir, embed, lm_head):
        self.cfg = json.load(open(os.path.join(serving_dir, "config.json")))
        self.dc = self.cfg["dflash_config"]
        self.f = safe_open(os.path.join(serving_dir, "model.safetensors"), framework="pt")
        self.w = _LazyFloat(self.f)  # read by serving name on use: no second full copy in RAM
        self.embed, self.lm_head = embed, lm_head

    def conv(self, layer, name, h):
        taps = int(self.dc["conv_kernel_size"])
        gs = int(self.dc["conv_group_size"])
        coef = F.linear(h, self.w[f"layers.{layer}.{name}.kernel_projection.weight"])
        coef = coef.reshape(h.shape[0], 2, taps, h.shape[-1] // gs)
        base = self.w[f"layers.{layer}.{name}.base_kernel"]
        bs = int(self.dc["block_size"])
        return grouped_conv(h, coef[:, 0], base[0], bs, gs), (coef[:, 1], base[1], bs, gs)

    def forward(self, taps, ids, anchor):
        c, w = self.cfg, self.w
        eps, hd = c["rms_norm_eps"], c["head_dim"]
        nh, nkv = c["num_attention_heads"], c["num_key_value_heads"]
        theta, window = c["rope_parameters"]["rope_theta"], c["sliding_window"]
        bs = int(self.dc["block_size"])
        ctx_pos = torch.arange(anchor)
        q_pos = torch.arange(anchor, anchor + bs)
        normed = rms(F.linear(taps[:anchor].float(), w["fc.weight"]), w["hidden_norm.weight"], eps)
        qids = torch.tensor([int(ids[anchor])] + [self.dc["mask_token_id"]] * (bs - 1))
        x = self.embed[qids].float()
        residual = None
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            residual = x if residual is None else x + residual
            h = rms(residual, w[p + "input_layernorm.weight"], eps)
            h, fin = self.conv(i, "attention_conv", h)
            q = F.linear(h, w[p + "self_attn.q_proj.weight"]).view(bs, nh, hd)
            k = F.linear(h, w[p + "self_attn.k_proj.weight"]).view(bs, nkv, hd)
            v = F.linear(h, w[p + "self_attn.v_proj.weight"]).view(bs, nkv, hd)
            q = rope(rms(q, w[p + "self_attn.q_norm.weight"], eps), q_pos, theta, hd)
            k = rope(rms(k, w[p + "self_attn.k_norm.weight"], eps), q_pos, theta, hd)
            kc = F.linear(normed, w[p + "self_attn.k_proj.weight"]).view(anchor, nkv, hd)
            vc = F.linear(normed, w[p + "self_attn.v_proj.weight"]).view(anchor, nkv, hd)
            kc = rope(rms(kc, w[p + "self_attn.k_norm.weight"], eps), ctx_pos, theta, hd)
            K = torch.cat((kc, k)).repeat_interleave(nh // nkv, dim=1)  # [A+bs, nh, hd]
            V = torch.cat((vc, v)).repeat_interleave(nh // nkv, dim=1)
            kpos = torch.cat((ctx_pos, q_pos))
            allowed = kpos[None, :] <= q_pos[:, None]  # causal draft layers (is_causal: true)
            if window:
                allowed &= kpos[None, :] > q_pos[:, None] - window
            scores = torch.einsum("qhd,khd->hqk", q, K) / math.sqrt(hd)
            scores = scores.masked_fill(~allowed[None], float("-inf"))
            attn = torch.einsum("hqk,khd->qhd", scores.softmax(-1), V).reshape(bs, nh * hd)
            attn = F.linear(attn, w[p + "self_attn.o_proj.weight"])
            attn = grouped_conv(attn, *fin)
            residual = attn + residual
            h = rms(residual, w[p + "post_attention_layernorm.weight"], eps)
            h, fin = self.conv(i, "mlp_conv", h)
            h = F.linear(F.silu(F.linear(h, w[p + "mlp.gate_proj.weight"])) * F.linear(h, w[p + "mlp.up_proj.weight"]),
                         w[p + "mlp.down_proj.weight"])
            x = grouped_conv(h, *fin)
        return rms(x + residual, w["norm.weight"], eps)

    def select(self, hidden, anchor_token):
        """vLLM _score_edges_reference over the 7 proposal slots (rows 1..7); slot 1's predecessor is the anchor."""
        top_k = int(self.dc["selector_top_k"])
        h = hidden[1:]
        unary, cand = chunked_logits(h, self.lm_head).topk(top_k, dim=-1)
        hp = F.linear(h, self.w["candidate_selector.hidden_projection.weight"])
        pred_ids = torch.cat((torch.full((1, top_k), anchor_token), cand[:-1]))
        pred = self.w["candidate_selector.predecessor_codebook"][pred_ids]
        succ = self.w["candidate_selector.successor_codebook"][cand]
        edges = torch.einsum("lpr,lcr->lpc", pred * hp[:, None, :], succ)
        return cand, unary, unary[:, None, :] + edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical", default=f"{HOME}/ai/data/drafter/ckpt/rt/canonical")
    ap.add_argument("--serving", default=f"{HOME}/ai/models/qwen4-35b-a3b-dflash2")
    ap.add_argument("--target", default=f"{HOME}/ai/models/qwen4-35b-a3b-w4a16-fp8ple")
    ap.add_argument("--contexts", default="300,2100")
    a = ap.parse_args()
    torch.manual_seed(0)

    from specforge.algorithms.objectives.inputs import prepare_blocks
    from specforge.loading import read_draft
    from specforge.modeling import build_draft_model

    idx = json.load(open(os.path.join(a.target, "model.safetensors.index.json")))["weight_map"]
    def target_tensor(k):
        with safe_open(os.path.join(a.target, idx[k]), framework="pt") as f:
            return f.get_tensor(k)
    embed_bf16 = target_tensor("model.language_model.embed_tokens.weight")
    head_bf16 = target_tensor("lm_head.weight")

    ckpt = read_draft(a.canonical)
    model = build_draft_model(ckpt.config, device="cpu", dtype=torch.float32)  # bound tables: untouched pages
    with safe_open(os.path.join(a.canonical, "model.safetensors"), framework="pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    assert not unexpected, unexpected
    owned = {k for k in model.state_dict()}
    print(f"loaded {len(owned)} owned tensors; not in checkpoint: {missing} (bound target tables, if any)")
    model.embed_tokens = _Embed(embed_bf16)  # the trainer binds the same target tensors (bf16 here)
    model.lm_head = None  # logits computed outside, chunked, from the same bf16 head
    model = model.eval()

    ref = VllmReference(a.serving, embed_bf16, head_bf16)
    cfg = ckpt.config
    report = {}
    for ctx in [int(x) for x in a.contexts.split(",")]:
        T = ctx + 16
        ids = torch.randint(0, 200000, (1, T))
        taps = (torch.randn(1, T, 5 * cfg.hidden_size) * 2.0).to(torch.bfloat16)
        batch = {"input_ids": ids, "hidden_states": taps.float(), "loss_mask": torch.ones(1, T, dtype=torch.long),
                 "attention_mask": torch.ones(1, T, dtype=torch.bool),
                 "anchors": torch.tensor([[ctx]]), "anchor_keep": torch.tensor([[True]])}
        blocks = prepare_blocks(cfg, batch, num_anchors=1)
        with torch.no_grad():
            out = model(blocks.input_ids, batch["hidden_states"], blocks.layer_inputs, output_logits=False)
            h_sf = out.hidden_states[0].float()
            h_ref = ref.forward(taps[0].float(), ids[0], ctx)
            cand_ref, unary_ref, scores_ref = ref.select(h_ref, int(ids[0, ctx]))
            unary_sf, cand_sf = chunked_logits(h_sf[1:], head_bf16).topk(16, dim=-1)
            scores_sf = model.candidate_selector.build_lattice(
                candidate_ids=cand_sf[None], unary_logits=unary_sf[None], hidden_states=h_sf[None, 1:],
                anchor_token_ids=ids[0, ctx:ctx + 1])[0]
        rel = ((h_sf - h_ref).norm() / h_ref.norm()).item()
        window = ref.cfg["sliding_window"]
        off_by_one = None
        if window and ctx > window:  # discrimination: a +-1 window error would be ~100x larger than fp32 noise
            off_by_one = []
            for w in (window - 1, window + 1):
                ref.cfg["sliding_window"] = w
                with torch.no_grad():
                    r = ref.forward(taps[0].float(), ids[0], ctx)
                off_by_one.append(((h_sf - r).norm() / r.norm()).item())
            ref.cfg["sliding_window"] = window
        same_ids = (cand_sf == cand_ref).float().mean().item()
        s_err = ((scores_sf - scores_ref).abs().max() / scores_ref.abs().max()).item() if same_ids == 1 else None
        report[ctx] = {"hidden_rel_err": rel, "rel_err_if_window_off_by_one": off_by_one, "max_abs_hidden_diff": (h_sf - h_ref).abs().max().item(),
                       "top16_ids_equal_frac": same_ids, "selector_scores_rel_err": s_err,
                       "block_input_ids": blocks.input_ids[0].tolist()[:3], "predecessors0": blocks.predecessors[0, 0].item()
                       if blocks.predecessors.dim() == 2 else blocks.predecessors[0, 0, 0].item(),
                       "anchor_token": int(ids[0, ctx])}
        print(ctx, json.dumps(report[ctx]), flush=True)
    # fp32 on CPU: 3e-5 at a 300-token context, 1-2e-4 at 2100 (longer softmax sums); any structural error
    # (wrong tap order, missing norm, conv side, window off by one) measured 2e-2 or more
    ok = all(r["hidden_rel_err"] < 1e-3 and r["top16_ids_equal_frac"] == 1.0
             and (r["selector_scores_rel_err"] or 1) < 1e-3
             and (r["rel_err_if_window_off_by_one"] is None
                  or min(r["rel_err_if_window_off_by_one"]) > 20 * r["hidden_rel_err"])
             for r in report.values())
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
