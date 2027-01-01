"""One-launch GDN decode step (gdn_lazy.py) vs main's three kernels (causal_conv1d_update + gdn86 update + gated rmsnorm):
errors vs fp64 (and whether outputs / states are bitwise main's) over consecutive steps, then CUDA-graph us per layer.
run: flock -s /tmp/qwen4-gpu.lock flock /tmp/qwen4-gpu1.lock ./run_gdn_test.sh /k/test_gdn_lazy.py"""
import importlib.util, json, sys, types
import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops import fused_gdn_decode_post_conv_mtp as T
from vllm.triton_utils import tl, triton
sys.path.insert(0, "/k")
try:
    from vllm.model_executor.layers.mamba.gdn import gdn_lazy as L
except ImportError:
    import gdn_lazy as L

dev = "cuda"
H, HV, K, V = 8, 16, 128, 128
D = 2 * H * K + HV * V
LW = HV * V + H * K + HV
MAXR = 8
CNT = torch.zeros(4096, dtype=torch.int32, device=dev)


def weights():
    return dict(w=(torch.randn(D, 4, device=dev) * 0.5).to(torch.bfloat16), A=torch.randn(HV, device=dev) * 0.5,
                dt=torch.randn(HV, device=dev) * 0.1, nw=(torch.rand(V, device=dev) + 0.5).to(torch.bfloat16))


def inputs(ntok):
    r = lambda *s: torch.randn(*s, device=dev).to(torch.bfloat16)
    return dict(x=r(ntok, D), a=r(ntok, HV), b=r(ntok, HV), z=r(ntok, HV, V))


def stock(W, I, S, C, idx, cu, acc, MM, bv=8):
    x = causal_conv1d_update(I["x"], C.transpose(-1, -2), W["w"], None, "silu", conv_state_indices=idx[:, 0],
                             num_accepted_tokens=acc, query_start_loc=cu, max_query_len=MM,
                             out=torch.empty_like(I["x"]))
    n, nreq = x.shape[0], idx.shape[0]
    out = torch.empty(n, HV, V, dtype=torch.bfloat16, device=dev)
    ss = torch.empty((n, HV, V // bv), device=dev)
    T._gdn_mtp_update_kernel[(V // bv, nreq, HV)](
        x, I["b"], I["a"], W["A"], W["dt"], S, idx, cu, acc, out, ss, D, HV, HV, S.stride(0), idx.stride(0), MM,
        K ** -0.5, H=H, HV=HV, K=K, V=V, BV=bv, num_warps=2)
    T._gdn_mtp_gated_rmsnorm_kernel[(nreq, HV, MM)](out, ss, I["z"], W["nw"], cu, HV * V, 1e-6, HV=HV, V=V,
                                                    NV=V // bv, SIGMOID_GATE=False, num_warps=2)
    return out


PF_LAYER = types.SimpleNamespace(out_proj=types.SimpleNamespace(weight=torch.zeros(2048, HV * V, dtype=torch.bfloat16, device=dev)))


def lazy(W, I, S, C, idx, cu, acc, MM, ctl, log, bv=None, warps=None):
    bv, warps = bv or L.BV, warps or L.warps(MM)
    n, nreq = I["x"].shape[0], idx.shape[0]
    out = torch.empty(n, HV, V, dtype=torch.bfloat16, device=dev)
    ss = torch.empty((n, HV, V // bv), device=dev)
    L._gdn_step_kernel[(V // bv, nreq, HV)](
        I["x"], I["b"], I["a"], W["A"], W["dt"], S, C, W["w"], I["z"], W["nw"], idx, cu, acc, ctl, log, out, ss,
        CNT, CNT[2048:], D, HV, HV, S.stride(0), C.stride(0), C.stride(1), W["w"].stride(0), HV * V, idx.stride(0),
        MAXR, K ** -0.5, 1e-6, H=H, HV=HV, K=K, V=V, BV=bv, MM=MM, CAP=L.CAP, SIGMOID_GATE=False, ONE=L.NOSCRATCH,
        **(L._pf_args(PF_LAYER, MM) if hasattr(L, "_pf_args") else {}),  # [l2pf] as decode() passes them
        num_warps=warps)
    return out


@triton.jit
def _mat_kernel(state, log, rep, start, req, out, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                V: tl.constexpr, CAP: tl.constexpr):
    i_hv, i_v = tl.program_id(0), tl.program_id(1)
    o_v, o_k = i_v * 8 + tl.arange(0, 8), tl.arange(0, K)
    LW: tl.constexpr = HV * V + H * K + HV
    p = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state + p)
    b_h = L.replay_log(b_h, log + req * CAP * LW, start, rep, i_hv, o_v, o_k, H, HV, K, V, CAP)
    tl.store(out + p, b_h)


def graph_us(fn, layers, reps=100):
    g = torch.cuda.CUDAGraph()
    fn(0); torch.cuda.synchronize()
    keep = []
    with torch.cuda.graph(g):
        for l in range(layers):
            keep.append(fn(l))
    for _ in range(5):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); s.record()
    for _ in range(reps):
        g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / reps / layers * 1000


def test(MM, nreq=2, steps=40, seed=1):
    """Lazy / eager steps against main's three kernels and an fp64 walk of the same projections over consecutive verify
    steps with random acceptance and random draft lengths."""
    L.CAP = L.ring_rows(MM)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    W = weights(); slots = 1 + nreq * MM
    S1 = torch.randn(slots, HV, V, K, device=dev) * 0.1
    C1 = torch.randn(slots, 3 + MM - 1, D, device=dev).to(torch.bfloat16)
    S2, C2 = S1.clone(), C1.clone()
    idx = torch.arange(1, 1 + nreq * MM, device=dev, dtype=torch.int32).view(nreq, MM)
    ctl = torch.zeros(4, MAXR, dtype=torch.int32, device=dev)
    log = torch.full((MAXR, L.CAP, LW), float("nan"), device=dev)
    acc, rep, start = [1] * nreq, [-1] * nreq, [0] * nreq
    ref = [S1[idx[r, 0]].double() for r in range(nreq)]
    e_main = e_lazy = e_smain = e_slazy = 0.0; same_out = same_state = True
    for s in range(steps):
        lens = [int(torch.randint(1, MM + 1, (1,), generator=g)) if s % 5 == 3 else MM for _ in range(nreq)]
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=dev)
        acct = torch.tensor(acc, dtype=torch.int32, device=dev)
        eager = [int(torch.rand(1, generator=g) < 0.1) for _ in range(nreq)]
        for r in range(nreq):
            ctl[0, r], ctl[1, r], ctl[2, r], ctl[3, r] = rep[r], start[r], r + 1, eager[r]
        I = inputs(int(cu[-1]))
        x = causal_conv1d_update(I["x"], C1.clone().transpose(-1, -2), W["w"], None, "silu", conv_state_indices=idx[:, 0],
                                 num_accepted_tokens=acct, query_start_loc=cu, max_query_len=MM,
                                 out=torch.empty_like(I["x"])).double()
        o1 = stock(W, I, S1, C1, idx, cu, acct, MM)
        o2 = lazy(W, I, S2, C2, idx, cu, acct, MM, ctl, log)
        assert int(CNT.abs().sum()) == 0
        same_out &= torch.equal(o1, o2)
        for r in range(nreq):
            m = 2 + lens[r]
            assert torch.equal(C1[idx[r, 0], :m], C2[idx[r, 0], :m]), (s, "conv")
            St, hist = ref[r], []
            for t in range(lens[r]):
                j = int(cu[r]) + t
                q, k, v = x[j, :H * K].view(H, K), x[j, H * K:2 * H * K].view(H, K), x[j, 2 * H * K:].view(HV, V)
                q = (q / (q.pow(2).sum(-1, True) + 1e-6).sqrt() * K ** -0.5).repeat_interleave(HV // H, 0)
                k = (k / (k.pow(2).sum(-1, True) + 1e-6).sqrt()).repeat_interleave(HV // H, 0)
                d = torch.exp(-W["A"].double().exp() * torch.nn.functional.softplus(I["a"][j].double() + W["dt"].double()))
                St = St * d[:, None, None]
                v = (v - torch.einsum("hvk,hk->hv", St, k)) * torch.sigmoid(I["b"][j].double())[:, None]
                St = St + v[:, :, None] * k[:, None, :]
                hist.append(St)
                o = torch.einsum("hvk,hk->hv", St, q)
                z = I["z"][j].double()
                o = o / (o.pow(2).mean(-1, True) + 1e-6).sqrt() * W["nw"].double() * z * torch.sigmoid(z)
                sc = o.pow(2).mean().sqrt()
                e_main = max(e_main, float((o1[j].double() - o).pow(2).mean().sqrt() / sc))
                e_lazy = max(e_lazy, float((o2[j].double() - o).pow(2).mean().sqrt() / sc))
            acc[r] = int(torch.randint(1, lens[r] + 1, (1,), generator=g))
            ref[r] = hist[acc[r] - 1]
            e_smain = max(e_smain, float((S1[idx[r, acc[r] - 1].long()].double() - ref[r]).norm() / ref[r].norm()))
            r0 = max(rep[r], 0)
            if eager[r]:
                e_slazy = max(e_slazy, float((S2[idx[r, acc[r] - 1].long()].double() - ref[r]).norm() / ref[r].norm()))
                rep[r] = -1
                continue
            if rep[r] < 0 or r0 + MM > min(L.CAP - MM, 9):
                start[r] = (start[r] + r0) % L.CAP; rep[r] = acc[r]
            else:
                rep[r] = r0 + acc[r]
            m = torch.empty(HV, V, K, device=dev)
            _mat_kernel[(HV, V // 8)](S2[int(idx[r, 0])], log, rep[r], start[r], r + 1, m, H=H, HV=HV, K=K, V=V,
                                      CAP=L.CAP, num_warps=2)
            same_state &= torch.equal(m, S1[idx[r, acc[r] - 1].long()])
            e_slazy = max(e_slazy, float((m.double() - ref[r]).norm() / ref[r].norm()))
    ok = e_lazy < 1.02 * e_main and e_slazy < 1.5 * e_smain
    print(json.dumps(dict(MM=MM, CAP=L.CAP, nreq=nreq, steps=steps, result="PASS" if ok else "FAIL", out_bitwise=same_out,
                          state_bitwise=same_state, out_relerr=[e_main, e_lazy], state_relerr=[e_smain, e_slazy])), flush=True)


def bench(MM, nreq, NL=30):
    L.CAP = L.ring_rows(MM)
    slots = 1 + nreq * MM
    W = [weights() for _ in range(NL)]
    I = [inputs(nreq * MM) for _ in range(NL)]
    S = [torch.randn(slots, HV, V, K, device=dev) * 0.1 for _ in range(NL)]
    C = [torch.randn(slots, 3 + MM - 1, D, device=dev).to(torch.bfloat16) for _ in range(NL)]
    log = [torch.zeros(MAXR, L.CAP, LW, device=dev) for _ in range(NL)]
    idx = torch.arange(1, 1 + nreq * MM, device=dev, dtype=torch.int32).view(nreq, MM)
    cu = torch.arange(0, nreq * MM + 1, MM, device=dev, dtype=torch.int32)
    acc = torch.ones(nreq, dtype=torch.int32, device=dev)
    ctl = torch.zeros(4, MAXR, dtype=torch.int32, device=dev)
    ctl[2] = torch.arange(MAXR)
    r = dict(MM=MM, nreq=nreq, CAP=L.CAP)
    r["main_3_kernels"] = round(graph_us(lambda l: stock(W[l], I[l], S[l], C[l], idx, cu, acc, MM), NL), 2)
    for rep in sorted({0, 1, MM // 2, L.CAP - MM}):
        ctl[0], ctl[3] = rep, 0
        r[f"lazy_rep{rep}" + ("+base" if rep + MM > min(L.CAP - MM, 9) else "")] = round(
            graph_us(lambda l: lazy(W[l], I[l], S[l], C[l], idx, cu, acc, MM, ctl, log[l]), NL), 2)
    ctl[0], ctl[3] = -1, 1
    r["eager"] = round(graph_us(lambda l: lazy(W[l], I[l], S[l], C[l], idx, cu, acc, MM, ctl, log[l]), NL), 2)
    print(json.dumps(r), flush=True)


if sys.argv[1:2] != ["none"]:
    for MM, nreq in ((3, 1), (3, 3), (8, 2), (2, 2), (4, 1), (5, 1), (6, 2), (7, 1)):
        test(MM, nreq)
    for MM, nreq in ((3, 1), (8, 1), (3, 2), (8, 2), (3, 4), (8, 4)):
        bench(MM, nreq)
