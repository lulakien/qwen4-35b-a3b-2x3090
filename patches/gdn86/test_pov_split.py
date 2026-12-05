"""[pov-split] GDN prefill run per token part (QwenGatedDeltaNetAttention.pov_attn_part, the state handed
from part to part) vs the unsplit stock path (_forward_core + gated RMSNorm) on the Qwen4 TP2 per-rank
shapes: outputs, final recurrent state, conv window, prefix-cache checkpoint (conv + recurrent), max
abs/rel error and bitwise equality; split run-to-run determinism; and the core's time split vs unsplit.

usage (in the vLLM image, 1 GPU, overlay mounted):
  docker run --rm --gpus '"device=0"' --entrypoint python3 -v $PWD/patches/gdn86:/k:ro \
    -v $PWD/patches/gdn86/qwen_gdn_linear_attn.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro \
    IMAGE /k/test_pov_split.py
"""
import json
import sys
import types

import torch
from torch import nn

import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as G
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

dev = "cuda"
H, HV, K, V, W = 8, 16, 128, 128, 4  # per rank (TP2): 16/32 heads -> 8/16
CONV_DIM = 2 * H * K + HV * V
SLOTS, SLOT, CKPT_SLOT = 8, 3, 5
PREFIX = "model.layers.0.linear_attn"


def make_layer():
    la = G.QwenGatedDeltaNetAttention.__new__(G.QwenGatedDeltaNetAttention)
    nn.Module.__init__(la)
    la.prefix = PREFIX
    la.tp_size, la.tp_rank = 2, 0
    la.num_k_heads, la.num_v_heads = 2 * H, 2 * HV
    la.head_k_dim, la.head_v_dim = K, V
    la.key_dim, la.value_dim = 2 * H * K, 2 * HV * V
    la.activation = "silu"
    la.beta_scale = 1.0
    la.gqa_interleaved_layout = False
    la.disable_tp_for_ba_proj = False
    la.use_replayssm = False
    la.enable_packed_recurrent_decode = False
    la._plans_replayssm_decode = True
    la.gdn_prefill_backend = "triton"
    la._fused_gdn_gated_rms_norm = None
    la.enable_fused_gdn_spec_decode = True
    g = torch.Generator(device=dev).manual_seed(1)
    la.conv1d = types.SimpleNamespace(
        weight=(torch.randn(CONV_DIM, 1, W, device=dev, generator=g) * 0.3).to(torch.bfloat16),
        bias=None)
    la.A_log = torch.randn(HV, device=dev, generator=g) * 0.5
    la.dt_bias = torch.randn(HV, device=dev, generator=g) * 0.1
    la.norm = types.SimpleNamespace(
        weight=(torch.rand(V, device=dev, generator=g) + 0.5).to(torch.bfloat16), bias=None, eps=1e-6,
        norm_before_gate=True, activation="sigmoid")
    la.__dict__["_checkpoint_buffer_spec"] = ((SLOTS, HV, V, K), torch.float32)
    la._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=W - 1)
    # forward_native of ChunkGatedDeltaRule
    la.__dict__["chunk_gated_delta_rule"] = lambda **kw: G.fla_chunk_gated_delta_rule(
        **{k: v for k, v in kw.items() if k != "aiter_prefill_metadata"})
    return la


class _WS:
    def get_simultaneous(self, *specs):
        return [torch.zeros(s, dtype=d, device=dev) for s, d in specs]


G.current_workspace_manager = lambda: _WS()


def make_caches(init: bool, seed: int):
    g = torch.Generator(device=dev).manual_seed(seed)
    state_len = W - 1 + 2  # + MTP=2 spec slots, as served
    if is_conv_state_dim_first():
        conv = torch.zeros(SLOTS, CONV_DIM, state_len, device=dev, dtype=torch.bfloat16)
    else:
        conv = torch.zeros(SLOTS, state_len, CONV_DIM, device=dev, dtype=torch.bfloat16)
    ssm = torch.zeros(SLOTS, HV, V, K, device=dev, dtype=torch.float32)
    if init:
        conv.copy_(torch.randn(conv.shape, device=dev, generator=g) * 0.5)
        ssm.copy_(torch.randn(ssm.shape, device=dev, generator=g) * 0.05)
    return conv, ssm


def make_md(n: int, init: bool, ckpt_off: int):
    cu = torch.tensor([0, n], dtype=torch.int32, device=dev)
    idx = torch.tensor([SLOT], dtype=torch.int32, device=dev)
    has = torch.tensor([init], dtype=torch.bool, device=dev)
    ckpt = None
    if ckpt_off:
        ckpt = MambaPrefillCheckpointMetadata(
            torch.tensor([ckpt_off], dtype=torch.int32, device=dev),
            torch.tensor([CKPT_SLOT], dtype=torch.int32, device=dev),
            offsets=[ckpt_off], query_lens=[n])
    return GDNAttentionMetadata(
        num_prefills=1, num_prefill_tokens=n, num_decodes=0, num_decode_tokens=0, num_spec_decodes=0,
        num_spec_decode_tokens=0, num_actual_tokens=n, checkpoint=ckpt, has_initial_state=has,
        non_spec_query_start_loc=cu, non_spec_state_indices_tensor=idx,
        chunk_indices=prepare_chunk_indices(cu, 64), chunk_offsets=prepare_chunk_offsets(cu, 64),
        prefill_query_start_loc=cu, prefill_state_indices=idx, prefill_has_initial_state=has)


def set_ctx(md):
    G.get_forward_context = lambda: types.SimpleNamespace(attn_metadata={PREFIX: md})


def bounds_for(n: int, parts: int):
    step = -(-n // parts)
    step += -step % 64
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def run_unsplit(la, md, qkvz, ba, caches):
    la.kv_cache = caches
    qkv_size = 2 * H * K + HV * V
    mixed_qkv, z = qkvz.split([qkv_size, HV * V], dim=-1)
    b, a = la.split_ba(ba)
    core = torch.empty(qkvz.shape[0], HV, V, dtype=torch.bfloat16, device=dev)
    la._forward_core(mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core)
    gate = z.reshape(z.shape[0], -1, V)
    la._rms_norm_gated_cuda(core, gate, core)
    return core.flatten(-2)


def run_split(la, md, qkvz, ba, caches, bounds):
    la.kv_cache = caches
    assert la.pov_split_metadata(qkvz) is md
    st = {"qkvz": qkvz, "ba": ba, "state": None}
    la.pov_split_init(st, md)
    out = torch.empty(qkvz.shape[0], HV * V, dtype=torch.bfloat16, device=dev)
    for a0, b0 in bounds:
        out[a0:b0] = la.pov_attn_part(md, st, a0, b0)
    return out


def err(x, y):
    d = (x.float() - y.float()).abs()
    rel = d / y.float().abs().clamp_min(1e-3)
    return {"max_abs": d.max().item(), "max_rel": rel.max().item(), "bitwise": bool(torch.equal(x, y))}


def conv_slot(conv, i):
    return conv[i] if is_conv_state_dim_first() else conv[i].t()


def case(la, n, parts, init, ckpt_off, seed=0):
    g = torch.Generator(device=dev).manual_seed(100 + seed)
    qkvz = (torch.randn(n, 2 * H * K + 2 * HV * V, device=dev, generator=g)).to(torch.bfloat16)
    ba = (torch.randn(n, 2 * HV, device=dev, generator=g)).to(torch.bfloat16)
    md = make_md(n, init, ckpt_off)
    set_ctx(md)
    c0 = make_caches(init, seed)
    ref_caches = tuple(t.clone() for t in c0)
    ref = run_unsplit(la, md, qkvz, ba, ref_caches)
    bounds = bounds_for(n, parts)
    out_caches = tuple(t.clone() for t in c0)
    out = run_split(la, md, qkvz, ba, out_caches, bounds)
    again_caches = tuple(t.clone() for t in c0)
    again = run_split(la, md, qkvz, ba, again_caches, bounds)
    torch.cuda.synchronize()
    r = {
        "n": n, "bounds": bounds, "init": init, "ckpt": ckpt_off,
        "out": err(out, ref),
        "ssm_state": err(out_caches[1][SLOT], ref_caches[1][SLOT]),
        "conv_state": err(conv_slot(out_caches[0], SLOT), conv_slot(ref_caches[0], SLOT)),
        "deterministic": bool(torch.equal(out, again) and torch.equal(out_caches[1], again_caches[1])
                              and torch.equal(out_caches[0], again_caches[0])),
    }
    if ckpt_off:
        r["ckpt_ssm"] = err(out_caches[1][CKPT_SLOT], ref_caches[1][CKPT_SLOT])
        r["ckpt_conv"] = err(conv_slot(out_caches[0], CKPT_SLOT), conv_slot(ref_caches[0], CKPT_SLOT))
    return r


def timing(la, n, parts, reps=20):
    g = torch.Generator(device=dev).manual_seed(7)
    qkvz = torch.randn(n, 2 * H * K + 2 * HV * V, device=dev, generator=g).to(torch.bfloat16)
    ba = torch.randn(n, 2 * HV, device=dev, generator=g).to(torch.bfloat16)
    md = make_md(n, True, 0)
    set_ctx(md)
    caches = make_caches(True, 0)
    bounds = bounds_for(n, parts)
    res = {}
    for name, fn in (("unsplit", lambda: run_unsplit(la, md, qkvz, ba, caches)),
                     ("split", lambda: run_split(la, md, qkvz, ba, caches, bounds))):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        res[name + "_us"] = round(s.elapsed_time(e) / reps * 1000, 1)
    return res


def main():
    torch.manual_seed(0)
    la = make_layer()
    # the per-part chunk metadata equals the builder's for one sequence
    for n in (3840, 3776, 512, 1952, 65):
        cu, ci, co = G._pov_part_meta(n, torch.device(dev))
        cu_ref = torch.tensor([0, n], dtype=torch.int32, device=dev)
        assert torch.equal(cu, cu_ref)
        assert torch.equal(ci, prepare_chunk_indices(cu_ref, 64)), n
        assert torch.equal(co, prepare_chunk_offsets(cu_ref, 64)), n
    results = []
    for n, parts in ((7616, 2), (7616, 3), (1024, 2), (4000, 2), (8192, 2)):
        b0 = bounds_for(n, parts)[0][1]
        for init in (False, True):
            for ckpt in (0, 1024, b0, b0 + 1088 if b0 + 1088 < n else 0):
                if ckpt and (ckpt % 64 or ckpt >= n):  # the scheduler only places them inside
                    continue
                results.append(case(la, n, parts, init, ckpt, seed=len(results)))
    ok = True
    for r in results:
        keys = [k for k in ("out", "ssm_state", "conv_state", "ckpt_ssm", "ckpt_conv") if k in r]
        bit = all(r[k]["bitwise"] for k in keys)
        ok &= bit and r["deterministic"]
        print(json.dumps({"n": r["n"], "bounds": r["bounds"], "init": r["init"], "ckpt": r["ckpt"],
                          "bitwise": bit, "det": r["deterministic"],
                          **{k: (r[k]["max_abs"], round(r[k]["max_rel"], 6)) for k in keys}}))
    for n in (7616, 3808):
        print(json.dumps({"timing_n": n, **timing(la, n, 2)}))
    print("PASS" if ok else "FAIL (not bitwise / not deterministic, see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
