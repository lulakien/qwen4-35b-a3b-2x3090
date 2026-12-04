#!/usr/bin/env python3
"""Write capture/qsa.py = ../qsa.py + a rank-0 dump hook for prefill calls.

The hook (env QWEN4_QSAMR_DUMP=<dir>) saves, for prefill calls with >= 1024
rows on cuda:0, the inputs of qsa_sparse_paged_attention: q, output gate,
top-k block ids, positions, token_to_req and the touched K/V pages re-packed
with an identity block table. QWEN4_QSAMR_DUMP_LAYERS (default "1,8") picks
the layer ordinals within each forward (calls with identical positions); at
most QWEN4_QSAMR_DUMP_MAX (default 24) files. Capture only; never serve with it.
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "qsa.py")).read()
hook = '''
_QSAMR_DUMP_STATE = {"key": None, "ordinal": 0, "files": 0}


def _qsamr_dump(q, k_cache, v_cache, indices, block_table, token_to_req,
                positions, output_gate, use_prefill_config):
    path = os.environ.get("QWEN4_QSAMR_DUMP", "")
    if (not path or not use_prefill_config or positions is None
            or q.shape[0] < 1024 or q.device.index != 0
            or k_cache.dtype != torch.bfloat16):
        return
    st = _QSAMR_DUMP_STATE
    key = (q.shape[0], int(positions[0]), int(positions[-1]))
    if key != st["key"]:
        st["key"], st["ordinal"] = key, 0
    ordinal = st["ordinal"]
    st["ordinal"] += 1
    layers = [int(x) for x in os.environ.get("QWEN4_QSAMR_DUMP_LAYERS", "1,8").split(",")]
    if ordinal not in layers or st["files"] >= int(os.environ.get("QWEN4_QSAMR_DUMP_MAX", "24")):
        return
    st["files"] += 1
    page = k_cache.shape[1]
    reqs = torch.unique(token_to_req).tolist()
    remap = {r: i for i, r in enumerate(reqs)}
    new_bt = torch.full((len(reqs), block_table.shape[1]), -1, dtype=torch.int32, device=q.device)
    kv_parts, base = [], 0
    for r in reqs:
        rows = token_to_req == r
        npg = (int(positions[rows].max()) + page) // page
        phys = block_table[r, :npg].long()
        kv_parts.append(torch.cat([k_cache[phys], v_cache[phys]], dim=-1).transpose(1, 2).contiguous())
        new_bt[remap[r], :npg] = torch.arange(base, base + npg, dtype=torch.int32, device=q.device)
        base += npg
    ttr = token_to_req.clone()
    for r in reqs:
        ttr[token_to_req == r] = remap[r]
    name = f"call_p{key[1]:07d}_n{key[0]}_l{ordinal}.pt"
    torch.save({"q": q.contiguous(), "gate": output_gate.view_as(q).contiguous(),
                "indices": indices.contiguous(), "positions": positions.contiguous(),
                "token_to_req": ttr, "block_table": new_bt, "kv": torch.cat(kv_parts),
                "layer_ordinal": ordinal}, os.path.join(path, name))
    logger.warning("qsamr capture: wrote %s", name)

'''
anchor = "\ndef qsa_sparse_paged_attention(\n"
assert src.count(anchor) == 1
src = src.replace(anchor, "\n" + hook + anchor, 1)
call_anchor = "    if valid_counts is None and qsa_fp8.use_fp8_decode_kernel("
assert src.count(call_anchor) == 1
src = src.replace(call_anchor, "    _qsamr_dump(q, k_cache, v_cache, indices, block_table, token_to_req,\n"
                  "                positions, output_gate, use_prefill_config)\n" + call_anchor, 1)
open(os.path.join(here, "qsa.py"), "w").write(src)
print("wrote capture/qsa.py")
