"""Lazy GDN state commit against the stock protocol, through the runner's own kernels (preprocess-align, pre-copy,
accepted-count scatter, postprocess-align) with several requests at once. Every step is one of
  verify   a random subset of requests in random row order, random draft lengths and acceptance
  tail     the same with the store-every-state flag (one-token prompt tail in the batch)
  mixed    states read and written by the stock kernels (a batch with prefill rows)
plus request replacement (finish / preempt -> new request in the same slot with a fresh state). Block size 32, so
boundaries are crossed all the time. Checks at every step: outputs equal; at the end of each request and at
every mixed step: running state and every block-boundary state (what the prefix cache hands out, also for a follow-up
turn that resumes at a boundary crossed during generation) equal to stock's, and to the state after exactly that many
tokens.
The new kernel may round differently: relative rms error below 2e-3 (bf16 outputs) and 1e-5 (states); conv exact.
run (all three files mounted over the image's): python3 /k/test_lazy_protocol.py"""
import json, sys, random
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
        self.on()
        kw = {}
        if self.lazy:
            kw = dict(lz_ptr=self.st.ctr, row_ctl_ptr=self.st.row_ctl, lz_stride=R, lz_force=int(force),
                      lz_eager=int(eager), LAZY=True)
        n = len(idx_map)
        U.preprocess_mamba_align_fused_kernel[(1,)](idx_map, self.col, computed, cu, self.acc, self.src, self.off, n,
                                                    BLOCK_SIZE=256, MAMBA_BLOCK_SIZE=B, **kw)
        self.ctx.run_fused_precopy(n, self.col, self.src, self.off, idx_map, lz_force=force and self.lazy)

    def post(self, idx_map, sampled, computed_new, lazy_step):
        self.on()
        kw = {}
        if self.lazy:
            kw = dict(lz_ptr=self.st.ctr, lz_stride=R, lz_lazy_step=int(lazy_step), LAZY=True, MM=self.MM, CAP=L.CAP)
        MH._scatter_num_accepted_kernel[(len(idx_map),)](idx_map, sampled, self.acc, **kw)
        self.ctx.run_fused_postprocess_align(len(idx_map), self.acc, self.col, computed_new, idx_map)


def main(MM, steps, seed):
    L.CAP = L.ring_rows(MM)
    torch.manual_seed(seed); rnd = random.Random(seed)
    NCOL = 24
    slots = 1 + R * (NCOL + MM)
    bt = torch.arange(1, slots, device=dev, dtype=torch.int32).view(R, NCOL + MM)  # append-only row, columns = blocks
    W = [G.weights() for _ in range(NLAY)]
    S = [torch.randn(slots, HV, V, K, device=dev) * 0.1 for _ in range(NLAY)]
    C = [torch.randn(slots, 3 + MM - 1, D, device=dev).to(torch.bfloat16) for _ in range(NLAY)]
    A, Z = Side(False, slots, MM, S, C, bt), Side(True, slots, MM, S, C, bt)
    comp = [0] * R; first = [0] * R
    truth = {}  # (request slot, column) -> per layer (state, conv window) after exactly (column + 1) * B tokens
    stat = dict(verify=0, tail=0, mixed=0, new=0, boundary_checked=0)

    def new(r):
        comp[r] = rnd.randint(1, 2 * B); first[r] = comp[r]
        for key in [k for k in truth if k[0] == r]:
            del truth[key]
        for l in range(NLAY):  # the "prefill" / prefix-cache hit leaves its state in the running column
            b = int(bt[r, (comp[r] - 1) // B])
            s, c = torch.randn(HV, V, K, device=dev) * 0.1, torch.randn(D, device=dev).to(torch.bfloat16)
            for side in (A, Z):
                side.S[l][b] = s; side.C[l][b, :3] = c
        A.add(r, comp[r]); Z.add(r, comp[r]); stat["new"] += 1

    def check(r):  # every boundary this request crossed: the saved block (state, conv window)
        for col in range(first[r] // B, comp[r] // B):
            if (col + 1) * B <= first[r]:
                continue
            b = int(bt[r, col])
            for l in range(NLAY):
                # absolute: a later turn that resumes here gets the state of the boundary, not of some tokens before it
                assert torch.equal(A.S[l][b], truth[r, col][l][0]), ("stock boundary state is not the boundary's", r, col)
                assert same(truth[r, col][l][0], Z.S[l][b], "boundary vs truth", 1e-5), ("boundary truth", r, col, l)
                assert torch.equal(Z.C[l][b, :3], truth[r, col][l][1]), ("boundary conv truth", r, col, l)
                assert same(A.S[l][b], Z.S[l][b], "boundary state", 1e-5), ("boundary state", r, col, l)
                assert torch.equal(A.C[l][b, :3], Z.C[l][b, :3]), ("boundary conv", r, col, l)
            stat["boundary_checked"] += 1

    for r in range(R):
        new(r)
    for step in range(steps):
        rows = rnd.sample(range(R), rnd.randint(1, R))
        for r in rows:
            if comp[r] + 2 * MM > NCOL * B or rnd.random() < 0.01:
                check(r); new(r)
        mode = rnd.choices(["verify", "tail", "mixed"], [0.86, 0.06, 0.08])[0]
        stat[mode] += 1
        lens = [MM if rnd.random() < 0.85 else rnd.randint(1, MM) for _ in rows]
        idx_map = i32(rows)
        cu = i32([sum(lens[:i]) for i in range(len(rows) + 1)])
        cgpu = i32(comp)
        for side in (A, Z):
            side.pre(idx_map, cgpu, cu, mode == "mixed", mode != "verify")
        assert torch.equal(A.acc, Z.acc) and torch.equal(A.col, Z.col)
        seq = [comp[r] + n for r, n in zip(rows, lens)]
        idx = torch.stack([bt[r, (q - 1) // B:(q - 1) // B + MM] for r, q in zip(rows, seq)]).contiguous()
        acc = A.acc[idx_map.long()].contiguous()
        if mode == "mixed":
            for i in range(len(rows)):
                b = int(idx[i, int(acc[i]) - 1])
                assert all(same(A.S[l][b], Z.S[l][b], "materialized", 1e-5) for l in range(NLAY)), (step, "materialized")
        for l in range(NLAY):
            I = G.inputs(sum(lens))
            o1 = G.stock(W[l], I, A.S[l], A.C[l], idx, cu, acc, MM)
            if mode == "mixed":
                o2 = G.stock(W[l], I, Z.S[l], Z.C[l], idx, cu, acc, MM)
            else:
                G.MAXR, G.CNT = R, G.CNT
                o2 = G.lazy(W[l], I, Z.S[l], Z.C[l], idx, cu, acc, MM, Z.st.row_ctl, Z.logs[l])
            if not same(o1, o2, "out", 2e-3):
                d = (o1.float() - o2.float()).abs().amax((1, 2))
                raise SystemExit(f"FAIL out step {step} {mode} layer {l} rows {rows} lens {lens} acc {acc.tolist()} "
                                 f"ctl {Z.st.row_ctl.tolist()} max diff per token {d.tolist()}")
        sampled = [rnd.choices([n, rnd.randint(1, n)], [0.4, 0.6])[0] for n in lens]
        for i, (r, s) in enumerate(zip(rows, sampled)):
            for t in range(s):  # the stock side just stored the state after every token of this step
                if (comp[r] + t + 1) % B == 0:
                    truth[r, (comp[r] + t + 1) // B - 1] = [
                        (A.S[l][int(idx[i, t])].clone(), A.C[l][int(idx[i, 0]), t:t + 3].clone()) for l in range(NLAY)]
            comp[r] += s
        for side in (A, Z):
            side.post(idx_map, i32(sampled), i32(comp), mode == "verify")
        assert torch.equal(A.acc, Z.acc)
    for r in range(R):
        check(r)
    print(json.dumps(dict(MM=MM, seed=seed, steps=steps, result="PASS", **stat, **WORST)), flush=True)


for MM, seed in ((3, 0), (3, 1), (8, 0), (8, 1), (8, 2), (2, 0), (5, 0), (6, 0)):
    main(MM, int(sys.argv[2]) if len(sys.argv) > 2 else 400, seed)
