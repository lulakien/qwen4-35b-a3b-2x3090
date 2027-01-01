"""TEST ONLY: after a narrowed step was prepared on the device, prepare the same step the stock way (the host knows the width) and compare every
tensor the graph reads. Report goes to QWEN4_DYNK_CHECK (a file)."""
import json
import os

import numpy as np
import torch

PATH = os.environ.get("QWEN4_DYNK_CHECK", "")
N = {"steps": 0, "bad": {}, "tensors": 0, "widths": {}}


def tensors(runner):
    out = {}

    def add(name, obj, depth=0):
        if isinstance(obj, torch.Tensor):
            if obj.is_cuda and obj.numel() < 3_000_000:
                out[name] = obj
        elif isinstance(obj, (list, tuple)) and depth < 3:
            for i, x in enumerate(obj):
                add(f"{name}[{i}]", x, depth + 1)
        elif isinstance(obj, dict) and depth < 3:
            for k, x in obj.items():
                add(f"{name}.{k}", x, depth + 1)

    for k in ("input_ids", "positions", "query_start_loc", "seq_lens", "is_padding"):
        add("in." + k, getattr(runner.input_buffers, k))
    bt = runner.block_tables
    add("bt.slot_mappings", bt.slot_mappings); add("bt.input_block_tables", bt.input_block_tables)
    for i, gs in enumerate(runner.attn_groups):
        for j, g in enumerate(gs):
            b = g.get_metadata_builder(0)
            for k, v in vars(b).items():
                add(f"g{i}.{j}.{type(b).__name__}.{k}", v)
    for k, v in vars(runner.model_state).items():
        if k not in ("model", "vllm_config"):
            add("ms." + k, v)
    rope = getattr(runner.model_state, "rope_state", None)
    if rope is not None:
        for k, v in vars(rope).items():
            add("rope." + k, v)
    lz = getattr(runner.model_state, "_lz", None)
    if lz is not None:
        add("lz.row_ctl", lz.row_ctl)
    return out


def check(runner, so, batch, desc, width):
    n, q, padded = batch.num_reqs, width + 1, desc.num_tokens
    now = tensors(runner)
    a = {k: v.clone() for k, v in now.items()}
    keep = (batch.logits_indices.clone(), batch.expanded_idx_mapping.clone(), batch.expanded_local_pos.clone(), batch.cu_num_logits.clone())
    so2 = type(so).__new__(type(so)); so2.__dict__.update(so.__dict__)
    so2.num_scheduled_tokens = {r: q for r in so.num_scheduled_tokens}
    so2.total_num_scheduled_tokens = n * q
    so2.scheduled_spec_decode_tokens = {r: list(t[:width]) for r, t in so.scheduled_spec_decode_tokens.items()}
    st, _ = runner.gather_batch_req_state(so2, False)
    b2 = runner.prepare_inputs(so2, st, desc, 0)
    bts, sm = runner.prepare_attn(b2)
    runner.model_state.prepare_attn(b2, desc.cg_mode, bts, sm, runner.attn_groups, runner.kv_cache_config)
    runner.model_state.prepare_inputs(b2, runner.req_states)
    for x, y, nm in zip(keep, (b2.logits_indices, b2.expanded_idx_mapping, b2.expanded_local_pos, b2.cu_num_logits), ("logits_indices", "expanded_idx", "expanded_pos", "cu_num_logits")):
        if not torch.equal(x, y): N["bad"][nm] = N["bad"].get(nm, 0) + 1
    for k in ("num_tokens", "num_tokens_after_padding", "num_draft_tokens", "num_reqs_after_padding"):
        if getattr(batch, k) != getattr(b2, k): N["bad"]["host." + k] = N["bad"].get("host." + k, 0) + 1
    for k in ("num_scheduled_tokens", "num_draft_tokens_per_req", "query_start_loc_np", "cu_num_logits_np"):
        x, y = getattr(batch, k), getattr(b2, k)
        if x.dtype != y.dtype or not np.array_equal(x, y): N["bad"]["host." + k] = N["bad"].get("host." + k, 0) + 1
    for k, v in now.items():
        x = a[k]
        if not torch.equal(x, v):
            d = (x != v).nonzero()
            # which index differs: entries past the padded token count are not read by this graph
            last = [int(d[:, c].min()) for c in range(d.shape[1])]
            key = f"{k} {tuple(v.shape)}"
            e = N["bad"].setdefault(key, {"steps": 0, "first_index_min": last, "inside": 0})
            e["steps"] += 1
            e["first_index_min"] = [min(p, r) for p, r in zip(e["first_index_min"], last)]
            e["inside"] += int(last[-1] < padded)
    N["steps"] += 1; N["tensors"] = len(now); N["widths"][f"{n}x{width}"] = N["widths"].get(f"{n}x{width}", 0) + 1
    if N["steps"] in (5, 50) or N["steps"] % 200 == 0:
        with open(PATH + f".{runner.dynk.tp.rank_in_group}", "w") as fh:
            json.dump(N, fh, indent=1)
