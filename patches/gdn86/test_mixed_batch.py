"""QWEN4_GDN_NOSCRATCH in the layer code: batches that mix verify rows and prefill rows (QwenGatedDeltaNetAttention.
_forward_core_fused_norm, verify rows through the one-launch kernel) against the stock path, which needs one state block per
draft position. Each case runs verify -> mixed -> verify on the same inputs, row order shuffled, 1-3 verify rows (ragged
lengths, random acceptance) next to 1-2 prefill rows. Checks: outputs of every row, the prefill rows' final states and conv
windows bitwise, and that the scratch blocks (NaN on our side) are neither read nor written.
CTRL=1: pure verify steps only, runs on base's gdn86 too; INPLACE=1: do not copy the inputs (the stock kernel overwrites them).
run (gdn86 files mounted, QWEN4_GDN_LAZY=1 QWEN4_GDN_NOSCRATCH=1): python3 /k/test_mixed_batch.py"""
import json, os, random, sys, types
import torch
sys.path.insert(0, "/k")
import test_pov_split as P
from vllm.model_executor.layers.mamba.gdn import gdn_lazy as L
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
H, HV, K, V, D, dev = P.H, P.HV, P.K, P.V, P.CONV_DIM, "cuda"
i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
WORST = 0.0
CTRL, INPLACE = os.environ.get("CTRL") == "1", os.environ.get("INPLACE") == "1"


def metadata(kinds, lens, idx, acc, init):
    n, tot = len(kinds), sum(lens)
    spec = [i for i in range(n) if kinds[i]]; pre = [i for i in range(n) if not kinds[i]]
    off = [sum(lens[:i]) for i in range(n + 1)]
    toks = lambda rows: torch.tensor([t for i in rows for t in range(off[i], off[i + 1])], device=dev)  # int64, as argsort gives
    cum = lambda rows: i32([sum(lens[i] for i in rows[:j]) for j in range(len(rows) + 1)])
    kw = dict(num_spec_decodes=len(spec), num_spec_decode_tokens=sum(lens[i] for i in spec), num_decodes=0, num_decode_tokens=0,
              num_prefills=len(pre), num_prefill_tokens=sum(lens[i] for i in pre), num_actual_tokens=tot,
              spec_sequence_masks=torch.tensor(kinds, device=dev), spec_token_indx=toks(spec), non_spec_token_indx=toks(pre),
              spec_state_indices_tensor=idx[torch.tensor(spec, device=dev)].contiguous(), spec_query_start_loc=cum(spec),
              num_accepted_tokens=i32([acc[i] for i in spec]))
    if pre:
        cu, has = cum(pre), torch.tensor([init[i] for i in pre], device=dev)
        slots = idx[torch.tensor(pre, device=dev), 0].contiguous()
        kw.update(has_initial_state=has, non_spec_query_start_loc=cu, non_spec_state_indices_tensor=slots, prefill_query_start_loc=cu,
                  prefill_state_indices=slots, prefill_has_initial_state=has, chunk_indices=P.prepare_chunk_indices(cu, 64),
                  chunk_offsets=P.prepare_chunk_offsets(cu, 64))
    return GDNAttentionMetadata(**kw), spec


def run(la, md, x, caches, lazy):
    L.NOSCRATCH, L.STATE, la._lz_log = (not CTRL, LZ, LOG) if lazy else (False, None, None)
    la.kv_cache = caches; P.set_ctx(md)
    out = torch.empty(x[0].shape[0], HV, V, dtype=torch.bfloat16, device=dev)
    la._forward_core_fused_norm_packed(mixed_qkvz=x[0] if INPLACE else x[0].clone(), ba=x[1] if INPLACE else x[1].clone(), core_attn_out=out)  # stock convolves in place
    return out


def case(la, MM, seed, widths=()):
    global WORST
    rnd = random.Random(seed); torch.manual_seed(seed); L.CAP = L.ring_rows(MM)
    ns, npre = rnd.randint(1, 3), rnd.randint(1, 2)
    kinds = [True] * ns + [False] * npre; rnd.shuffle(kinds); n = len(kinds)
    idx = torch.arange(1, 1 + n * MM, device=dev, dtype=torch.int32).view(n, MM)
    S = torch.randn(1 + n * MM, HV, V, K, device=dev) * 0.05
    C = (torch.randn(1 + n * MM, 3 + MM - 1, D, device=dev) * 0.5).to(torch.bfloat16)
    A, Z = (C.clone(), S.clone()), (C.clone(), S.clone())
    scratch = idx[:, 1:].flatten().long(); Z[0][scratch] = float("nan"); Z[1][scratch] = float("nan")
    acc, rep, start = [1] * n, [-1] * n, [0] * n
    rows = [i for i in range(n) if kinds[i]]
    for step, mixed in enumerate((False,) * 5 if CTRL else (False, False, True, True, False)):
        live = list(range(n)) if mixed else rows
        lens = [(MM if rnd.random() < .7 else rnd.randint(1, MM)) if kinds[i] else rnd.randint(2, 700) for i in live]
        if widths and not mixed:
            lens = [rnd.choice(widths)] * len(live)  # dynk: one width for the batch
        init = [rnd.random() < .7 for _ in live]
        md, spec = metadata([kinds[i] for i in live], lens, idx[torch.tensor(live, device=dev)], [acc[i] for i in live], init)
        tot = sum(lens)
        x = (torch.randn(tot, 2 * H * K + 2 * HV * V, device=dev).to(torch.bfloat16), torch.randn(tot, 2 * HV, device=dev).to(torch.bfloat16))
        LZ.row_ctl[:, :len(live)] = i32([[rep[i] for i in live], [start[i] for i in live], live, [0 if kinds[i] else 1 for i in live]])
        LZ.mixed_ctl = LZ.row_ctl.index_select(1, torch.tensor(spec, device=dev)) if mixed else None
        o1, o2 = run(la, md, x, A, False), run(la, md, x, Z, True)
        e = float((o1.float() - o2.float()).norm() / o1.float().norm()); WORST = max(WORST, e)
        assert e < 2e-3, (MM, seed, step, "out", e)
        if mixed:
            p = md.non_spec_token_indx.long(); assert torch.equal(o1[p], o2[p]), "prefill rows' outputs"
            b = md.prefill_state_indices.long()
            assert torch.equal(A[1][b], Z[1][b]) and torch.equal(A[0][b, :3], Z[0][b, :3]), "prefill rows' states"
        assert Z[0][scratch].isnan().all() and Z[1][scratch].isnan().all(), "scratch written"
        for j in spec:
            i = live[j]; acc[i] = rnd.randint(1, lens[j]); r0 = max(rep[i], 0)
            if rep[i] < 0 or r0 + MM > min(L.CAP - MM, 9):
                start[i], rep[i] = (start[i] + r0) % L.CAP, acc[i]
            else:
                rep[i] = r0 + acc[i]
    return ns, npre


la = P.make_layer()
la.gdn_decode_kernel, la.layer_norm_epsilon = "cuda", 1e-6
assert CTRL or L.NOSCRATCH
la.out_proj = types.SimpleNamespace(weight=torch.zeros(2048, HV * V, dtype=torch.bfloat16, device=dev))
LZ = L.KERNEL_STATE = L.LazyState(8, H, HV, K, V, dev)
for MM, widths in ((8, ()), (8, (3, 4, 6, 8)), (3, ()), (4, ()), (2, ()), (5, ())):
    LOG = torch.full((8, L.ring_rows(MM), HV * V + H * K + HV), float("nan"), device=dev)
    for seed in range(40):
        case(la, MM, seed, widths)
    print(json.dumps(dict(MM=MM, widths=widths, preload=bool(getattr(L, "_pf_args", lambda *a: 0)(la, MM)), ctrl=CTRL, cases=40, mixed_steps=0 if CTRL else 80, result="PASS", worst_out_relerr=WORST)), flush=True)
