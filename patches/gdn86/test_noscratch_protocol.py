"""QWEN4_GDN_NOSCRATCH: the lazy GDN protocol without per-draft-position state blocks, against the stock protocol (which has
them), through the runner's own kernels. Every batch is a random mix of verify rows (random lengths and acceptance),
one-token prompt tails (padded with drafts that are always rejected) and prefill chunks (the chunk kernel reads and writes
the running block; emulated here), plus requests that are replaced by new ones. Block size 32.
Checks: outputs of verify / tail rows; the state a prefill row starts from; every block-boundary state; and that NOTHING
past the highest running column of a request is ever written (the blocks are NaN and must stay NaN; reading one would
turn the outputs into NaN). Tolerances as in test_lazy_protocol.py.
run (all files mounted over the image's, QWEN4_GDN_LAZY=1 QWEN4_GDN_NOSCRATCH=1): python3 /k/test_noscratch_protocol.py none [steps]"""
import json, sys, random, types
import numpy as np
import torch
sys.path.insert(0, "/k")
from vllm.model_executor.layers.mamba.gdn import gdn_lazy as L
from vllm.v1.worker import mamba_utils as U
from vllm.v1.worker.gpu.model_states import mamba_hybrid as MH
import test_gdn_lazy as G  # helpers; needs argv[1] == "none"

dev, B, NLAY = "cuda", 32, 2
H, HV, K, V, D, R = G.H, G.HV, G.K, G.V, G.D, 4
i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)


WORST = {}


def same(a, b, what, tol):
    e = float((a.float() - b.float()).norm() / a.float().norm())
    WORST[what] = max(WORST.get(what, 0.0), e)
    return e < tol  # False for NaN


class Side:
    def __init__(self, lazy, slots, MM, S, C, bt):
        self.lazy, self.MM, self.bt = lazy, MM, bt
        self.S, self.C = [s.clone() for s in S], [c.clone() for c in C]
        L.STATE = None
        if lazy:
            self.st = L.LazyState(R, H, HV, K, V, dev)
            self.logs = [torch.full((R, L.CAP, G.LW), float("nan"), device=dev) for _ in S]
        n = 2 * NLAY
        ctx = self.ctx = object.__new__(U.MambaSpecDecodeGPUContext)
        z = lambda dt=torch.int64: torch.zeros(n, dtype=dt, device=dev)
        ctx.state_base_addrs, ctx.state_block_strides, ctx.state_elem_sizes = z(), z(), z(torch.int32)
        ctx.state_inner_sizes, ctx.state_conv_widths, ctx.state_group_indices = z(), z(torch.int32), z(torch.int32)
        ctx.state_dim_row_count, ctx.state_dim_row_stride, ctx.log_addrs = z(torch.int32), z(), z()
        for l in range(NLAY):
            c, s = self.C[l], self.S[l]
            ctx.state_base_addrs[2 * l], ctx.state_base_addrs[2 * l + 1] = c.data_ptr(), s.data_ptr()
            ctx.state_block_strides[2 * l], ctx.state_block_strides[2 * l + 1] = c.stride(0) * 2, s.stride(0) * 4
            ctx.state_elem_sizes[2 * l], ctx.state_elem_sizes[2 * l + 1] = 2, 4
            ctx.state_conv_widths[2 * l], ctx.state_inner_sizes[2 * l] = c.size(1), c.stride(1)
            ctx.state_inner_sizes[2 * l + 1] = s[0].numel()
            if lazy:
                ctx.log_addrs[2 * l + 1] = self.logs[l].data_ptr()
        ctx.num_states, ctx.block_size, ctx.is_initialized, ctx.replayssm = n, B, True, None
        ctx.num_accepted_tokens_snapshot = torch.zeros(R, dtype=torch.int32, device=dev)
        ctx.block_table_ptrs = torch.tensor([bt.data_ptr()], dtype=torch.int64, device=dev)
        ctx.block_table_stride_req = bt.stride(0)
        self.acc = torch.ones(R, dtype=torch.int32, device=dev)
        self.col = torch.zeros(R, dtype=torch.int32, device=dev)
        self.src, self.off = torch.zeros_like(self.col), torch.zeros_like(self.col)

    def on(self):
        L.STATE = self.st if self.lazy else None

    def add(self, r, computed):
        self.acc[r] = 1
        self.col[r] = (computed - 1) // B
        if self.lazy:
            self.st.ctr[0, r] = -1

    def pre(self, idx_map, computed, cu, force, eager):
        """eager: list of 0/1 per batch row (Z side only); rows with a prefill chunk or a one-token prompt tail"""
        self.on()
        kw = {}
        if self.lazy:
            kw = dict(lz_ptr=self.st.ctr, row_ctl_ptr=self.st.row_ctl, lz_stride=R, lz_force=0, lz_eager=0, LAZY=True)
        n = len(idx_map)
        U.preprocess_mamba_align_fused_kernel[(1,)](idx_map, self.col, computed, cu, self.acc, self.src, self.off, n,
                                                    BLOCK_SIZE=256, MAMBA_BLOCK_SIZE=B, **kw)
        self.ctx.run_fused_precopy(n, self.col, self.src, self.off, idx_map, lz_force=False)
        if self.lazy:
            self.st.row_ctl[3, :n] = i32(eager)

    def post(self, idx_map, sampled, computed_new, lazy_step):
        self.on()
        kw = {}
        if self.lazy:
            kw = dict(lz_ptr=self.st.ctr, lz_stride=R, lz_lazy_step=0, LAZY=True, MM=self.MM, CAP=L.CAP,
                      row_eager_ptr=self.st.row_ctl[3], PER_ROW=True)
        MH._scatter_num_accepted_kernel[(len(idx_map),)](idx_map, sampled, self.acc, **kw)
        self.ctx.run_fused_postprocess_align(len(idx_map), self.acc, self.col, computed_new, idx_map)



class Runner:
    """The runner's own preprocess_state / postprocess_state (mamba_hybrid.py) on the Z side's buffers."""
    def __init__(self, side, MM):
        M = MH.MambaHybridModelState
        self._lz, self._mamba_ctx, self.prefix_caching, self.device = side.st, side.ctx, True, torch.device(dev)
        self.vllm_config = types.SimpleNamespace(num_speculative_tokens=MM - 1)
        self._mamba_state_idx_gpu, self.num_accepted_tokens_gpu = side.col, side.acc
        self._mamba_src_col_gpu, self._mamba_src_off_gpu = side.src, side.off
        self._lz_lazy_step, self.recoverssm, self._use_replayssm_trackers = False, None, False
        self._publish_replayssm_trackers = lambda *a: None
        for f in ("preprocess_state", "postprocess_state", "_lz_post_kwargs"):
            setattr(self, f, types.MethodType(getattr(M, f), self))


def main(MM, steps, seed, widths=()):
    L.CAP = L.ring_rows(MM); nan = float("nan")
    torch.manual_seed(seed); rnd = random.Random(seed)
    NCOL = 24
    slots = 1 + R * (NCOL + MM)
    bt = torch.arange(1, slots, device=dev, dtype=torch.int32).view(R, NCOL + MM)
    W = [G.weights() for _ in range(NLAY)]
    S = [torch.randn(slots, HV, V, K, device=dev) * 0.1 for _ in range(NLAY)]
    C = [torch.randn(slots, 3 + MM - 1, D, device=dev).to(torch.bfloat16) for _ in range(NLAY)]
    A, Z = Side(False, slots, MM, S, C, bt), Side(True, slots, MM, S, C, bt)
    run = Runner(Z, MM)
    comp = [0] * R; first = [0] * R; top = [0] * R; prompt = [0] * R  # prompt rows a request still has to run
    truth, stat = {}, dict(verify=0, tail=0, prefill=0, mixed_steps=0, new=0, boundary_checked=0, narrow=0, narrow_earlier_block=0)

    def new(r):
        comp[r] = rnd.randint(1, 2 * B); first[r] = comp[r]; top[r] = (comp[r] - 1) // B
        for key in [k for k in truth if k[0] == r]:
            del truth[key]
        for l in range(NLAY):
            Z.S[l][bt[r].long()] = nan; Z.C[l][bt[r].long()] = nan
            b = int(bt[r, top[r]])
            s, c = torch.randn(HV, V, K, device=dev) * 0.1, torch.randn(D, device=dev).to(torch.bfloat16)
            for side in (A, Z):
                side.S[l][b] = s; side.C[l][b, :3] = c
        A.add(r, comp[r]); Z.add(r, comp[r]); stat["new"] += 1; prompt[r] = rnd.randint(0, 5)

    def check(r):
        for col in range(first[r] // B, comp[r] // B):
            if (col + 1) * B <= first[r]:
                continue
            b = int(bt[r, col])
            for l in range(NLAY):
                assert same(truth[r, col][l][0], Z.S[l][b], "boundary vs truth", 1e-5), ("boundary truth", r, col, l)
                assert torch.equal(Z.C[l][b, :3], truth[r, col][l][1]), ("boundary conv truth", r, col, l)
            stat["boundary_checked"] += 1

    for r in range(R):
        new(r)
    for step in range(steps):
        rows = rnd.sample(range(R), rnd.randint(1, R))
        kinds, lens = [], []
        for r in rows:
            if comp[r] + 2 * MM > NCOL * B or rnd.random() < 0.08:
                check(r); new(r)
            # life of a request: some prefill chunks, often a padded one-token tail as the last one, then verify rows
            kind = "verify" if not prompt[r] else "tail" if prompt[r] == 1 and rnd.random() < 0.6 else "prefill"
            prompt[r] = max(prompt[r] - 1, 0)
            n = MM if rnd.random() < 0.85 else rnd.randint(1, MM)
            if kind == "prefill":  # a chunk never runs past a block boundary here (no checkpoint to save the state)
                n = min(rnd.randint(1, MM), B - comp[r] % B)
            kinds.append(kind); lens.append(n); stat[kind] += 1
        sched = list(lens)
        if widths and all(k == "verify" for k in kinds):  # dynk: scheduled for MM tokens, the GPU verifies fewer
            w = rnd.choice(widths); lens, sched = [w] * len(rows), [MM] * len(rows); stat["narrow"] += w < MM
            stat["narrow_earlier_block"] += sum((comp[r] + w - 1) // B != (comp[r] + MM - 1) // B for r in rows)
        idx_map, cu, cgpu = i32(rows), i32([sum(lens[:i]) for i in range(len(rows) + 1)]), i32(comp)
        eager = [int(k != "verify") for k in kinds]
        A.pre(idx_map, cgpu, cu, False, eager)
        Z.on()
        run.preprocess_state(types.SimpleNamespace(
            num_reqs=len(rows), idx_mapping=idx_map, query_start_loc=cu, num_scheduled_tokens=np.array(sched, dtype=np.int32),
            is_prefilling_np=np.array([k != "verify" for k in kinds]), prefill_runs_as_decode_np=np.array([k == "tail" for k in kinds])),
            None, None, cgpu)
        assert torch.equal(A.col, Z.col)
        seq = [comp[r] + n for r, n in zip(rows, lens)]
        idx = torch.stack([bt[r, (q - 1) // B:(q - 1) // B + MM] for r, q in zip(rows, seq)]).contiguous()
        for r, q in zip(rows, seq):
            top[r] = max(top[r], (q - 1) // B)
        accA, accZ = A.acc[idx_map.long()].contiguous(), Z.acc[idx_map.long()].contiguous()
        for i, r in enumerate(rows):
            assert int(Z.st.row_ctl[0, i]) >= 0 or int(accZ[i]) == 1, "log unused but num_accepted > 1"
        spec = [i for i, k in enumerate(kinds) if k != "prefill"]; pre = [i for i, k in enumerate(kinds) if k == "prefill"]
        stat["mixed_steps"] += bool(spec and pre)
        tok = [t for i in spec for t in range(int(cu[i]), int(cu[i + 1]))]
        sub = i32(spec).long(); cu2 = i32([sum(lens[i] for i in spec[:j]) for j in range(len(spec) + 1)])
        assert Z.st.row_ctl[3, :len(rows)].tolist() == eager
        ctl = Z.st.row_ctl if not pre else Z.st.mixed_ctl
        for l in range(NLAY):
            I = G.inputs(sum(lens))
            for i in pre:
                src = int(idx[i, int(accA[i]) - 1]); s0 = int(idx[i, 0]); a0 = int(accA[i]) - 1
                assert same(A.S[l][src], Z.S[l][s0], "prefill start", 1e-5), (step, "prefill start", l)
                assert torch.equal(A.C[l][s0, a0:a0 + 3], Z.C[l][s0, :3]), (step, "prefill conv start", l)
            o1 = G.stock(W[l], I, A.S[l], A.C[l], idx, cu, accA, MM)
            if spec:
                J = {k: v[i32(tok).long()] for k, v in I.items()}
                G.MAXR = ctl.shape[1]
                o2 = G.lazy(W[l], J, Z.S[l], Z.C[l], idx[sub].contiguous(), cu2, accZ[sub].contiguous(), MM, ctl, Z.logs[l])
                live = [t for i, j in zip(spec, range(len(spec))) for t in range(int(cu[i]), int(cu[i]) + (1 if kinds[i] == "tail" else lens[i]))]
                pos = {t: p for p, t in enumerate(tok)}
                assert same(o1[i32(live).long()], o2[i32([pos[t] for t in live]).long()], "out", 2e-3), (step, "out", l, kinds, lens)
            for i in pre:
                s0 = int(idx[i, 0])
                Z.S[l][s0] = A.S[l][int(idx[i, lens[i] - 1])]; Z.C[l][s0, :3] = A.C[l][s0, lens[i] - 1:lens[i] + 2]
        sampA, sampZ = [], []
        for i, (r, k, n) in enumerate(zip(rows, kinds, lens)):
            s = n if k == "prefill" else 1 if k == "tail" else rnd.choices([n, rnd.randint(1, n)], [0.4, 0.6])[0]
            for t in range(s):
                if (comp[r] + t + 1) % B == 0:
                    truth[r, (comp[r] + t + 1) // B - 1] = [
                        (A.S[l][int(idx[i, t])].clone(), A.C[l][int(idx[i, 0]), t:t + 3].clone()) for l in range(NLAY)]
            comp[r] += s; sampA.append(s); sampZ.append(rnd.randint(0, 1) if k == "prefill" else s)
        A.post(idx_map, i32(sampA), i32(comp), None); Z.on()
        run.postprocess_state(idx_map, i32(sampZ), i32(comp))
        for r in range(R):
            b = bt[r, top[r] + 1:].long()
            assert all(Z.S[l][b].isnan().all() and Z.C[l][b].isnan().all() for l in range(NLAY)), (step, "scratch written", r)
    for r in range(R):
        check(r)
    print(json.dumps(dict(MM=MM, widths=widths, preload=bool(getattr(L, "_pf_args", lambda *a: 0)(G.PF_LAYER, MM)), seed=seed, steps=steps, result="PASS", **stat, **WORST)), flush=True)


assert L.NOSCRATCH
DK = (3, 4, 6, 8)
for MM, seed, widths in ((3, 0, ()), (3, 1, ()), (8, 0, ()), (8, 1, DK), (8, 2, DK), (8, 3, DK), (2, 0, ()), (4, 0, ()), (5, 0, ())):
    main(MM, int(sys.argv[2]) if len(sys.argv) > 2 else 400, seed, widths)
