"""[pfcfg] QWEN4_POV_FINALMIX and QWEN4_POV_EARLY_PLE against references, on two GPUs, without a server.

1. model._sp_tail with the final mixer (attention reduce-scatter -> MLP mix -> all-gather -> fake MoE -> reduce-scatter -> final
   mix -> all-gather) vs the same math on whole, NCCL-reduced tensors, cut into the same row ranges: bitwise equal, random
   lengths, slow kernels in between (stream races show up as differences). Also the largest difference to the old path
   (4 streams gathered, mixer over all rows in one GEMM): rounding only.
2. _ple_early_reduce: bytes equal to the owner's rows while other collectives run and the buffer is rewritten every round.
usage: scripts/gpu_test.sh pov test_finalmix.py -e QWEN4_PREFILL_OVERLAP=1 -e QWEN4_POV_PIPE=1 -e QWEN4_POV_ATTN_SPLIT=1 \
  -e QWEN4_POV_HCSP=1 -e QWEN4_POV_FINALMIX=1 -e QWEN4_POV_EARLY_PLE=1 -e TRITON_CACHE_DIR=/root/.cache/triton \
  -v $PWD/patches/pov/model.py:$N/model.py:ro -v $PWD/patches/pov/hcsp_ops.py:$N/ops/hcsp_ops.py:ro
  (N=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia)
"""
import os
import random
import sys
import types
import uuid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CAP, H, HC, LR = 64 << 20, 2048, 4, 256
ROUNDS = int(os.environ.get("ROUNDS", "150"))


class ReplicatedLinear:  # the two names _sp_weight() accepts
    def __init__(self, w):
        self.weight, self.bias = w, None


class MergedColumnParallelLinear(ReplicatedLinear):
    pass


def make_hc(g, dev, combine):
    w = lambda *s: torch.randn(*s, dtype=torch.bfloat16, device=dev, generator=g)  # noqa: E731
    hc = types.SimpleNamespace(
        use_combine=combine, hc_lowrank=LR, hc_count=HC, hidden_size=H, pad_size=12 if combine else 0,
        hc_norm=types.SimpleNamespace(weight=w(HC * H) * 0.1), config=types.SimpleNamespace(rms_norm_eps=1e-6),
        input_mix_weight_up=ReplicatedLinear(w(HC * H, LR) * 0.02))
    if combine:
        hc.input_mix_weight_down_block_inject = MergedColumnParallelLinear(w(LR + HC + 12, HC * H) * 0.02)
    else:
        hc.input_mix_weight_down = ReplicatedLinear(w(LR, HC * H) * 0.02)
    return hc


def worker(rank):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29574")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    dev = torch.device("cuda", rank)
    from cear import CopyEngineAllReduce, create_shm
    from vllm.models.qwen4_exp.nvidia import model as M
    from vllm.models.qwen4_exp.nvidia.ops import hc as O, hcsp_ops as S

    assert M._POV_FINALMIX and M._POV_EARLY_PLE and M._POV_SPLIT
    names = [f"fm_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        create_shm(names[0], CAP)
    dist.barrier()
    ce = CopyEngineAllReduce(names[0], rank, CAP, dev, pieces=10)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    M._pov_ce = lambda: ce
    same = torch.Generator(device=dev).manual_seed(7)  # both ranks draw the same
    mine = torch.Generator(device=dev).manual_seed(100 + rank)
    rnd = random.Random(5)
    bf = lambda g, *s: torch.randn(*s, dtype=torch.bfloat16, device=dev, generator=g)  # noqa: E731
    mlp_hc, mixer = make_hc(same, dev, True), make_hc(same, dev, False)
    big = torch.randn(3000, 3000, device=dev)
    slow = lambda: [torch.mm(big, big) for _ in range(rnd.randrange(3))]  # noqa: E731
    scale = (0.7, 0.45)

    def fake_mlp(layer, x):
        M._sp_poll()
        slow()
        return x * scale[rank]

    M._sp_mlp = fake_mlp
    layer = types.SimpleNamespace(mlp_hyper_connection=mlp_hc)

    def ar(x):
        r = x.clone()
        dist.all_reduce(r)
        return r

    def mix(hc, hs, block, inj):
        hs2, xn = O.hc_combine_norm(hs, block, inj, hc.hc_norm.weight, 1e-6, HC)
        w = (hc.input_mix_weight_down_block_inject if hc.use_combine else hc.input_mix_weight_down).weight
        down = S.mm_rows(xn, w)
        out = hs.new_empty(hs.shape[0], H)
        S.up_gate_mix(O.hc_silu(down[:, :LR], HC), xn, hc.input_mix_weight_up.weight, out)
        return hs2, out, down[:, LR:LR + HC]

    def state(hs, inj, bounds, rows, n, like):
        sp = M._sp_new(rows, n, like)
        for i, (a, _) in enumerate(bounds):
            o = rows[i][0]
            sp["hs"][i], sp["inj"][i] = hs[a + o[0]:a + o[1]], inj[a + o[0]:a + o[1]]
        return sp

    bad = torch.zeros((), dtype=torch.int64, device=dev)
    worst, size = torch.zeros((), device=dev), torch.zeros((), device=dev)
    for it in range(ROUNDS):
        n = rnd.choice((7616, 7168, 7616 - 64, 1100, 1024, 4097, rnd.randrange(1024, 8192)))
        bounds = M._pov_bounds(n)
        halves = []
        for a, b in bounds:
            k = min(max(round((b - a) * 0.54 / 128) * 128, 1), b - a - 1)
            halves.append(((0, k), (k, b - a)))
        rows = [(h[rank], h[1 - rank]) for h in halves]
        hs, inj, part = bf(same, n, HC * H), bf(same, n, HC), bf(mine, n, H)
        ref_in = ar(part)
        ref = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        for (a, _), hv in zip(bounds, halves):
            for u, v in hv:
                r = slice(a + u, a + v)
                h1, x1, j1 = mix(mlp_hc, hs[r], ref_in[r], inj[r])
                moe = ((x1 * scale[0]).float() + (x1 * scale[1]).float()).to(torch.bfloat16)
                ref[r] = mix(mixer, h1, moe, j1)[1]
        for final in (True, False):
            M._POV_FINAL["mixer"], M._POV_FINAL["x"] = (mixer if final else None), None
            slow()
            res = M._sp_tail(layer, "last", state(hs, inj, bounds, rows, n, part), part.clone(), None, bounds, ce)
            if final:
                got = M._POV_FINAL["x"]
                M._POV_FINAL["x"] = None
                bad += (got != ref).any()
                keep = got.clone()
            else:
                old = mix(mixer, res[0], res[1], res[2])[1]
                worst = torch.maximum(worst, (old.float() - keep.float()).abs().max())
                size = torch.maximum(size, old.float().abs().max())
        del res, got, old, keep
    fails = int(bad)
    print(f"rank {rank}: final mixer, {ROUNDS} rounds: {fails} not bitwise equal; vs the old whole-row mixer: "
          f"max diff {float(worst):.3g} at max value {float(size):.3g}", flush=True)

    # 2. early n-gram all-reduce
    st = torch.cuda.Stream(dev)
    emb = types.SimpleNamespace(_prefetch_stream=st, tp_size=2, etp_data_parallel_size=1, reduce_results=True,
                                _prefetch_buffer=torch.empty(8192, 4, 512, dtype=torch.float8_e4m3fn, device=dev))
    buf = emb._prefetch_buffer
    wrong, unused = torch.zeros((), dtype=torch.int64, device=dev), 0
    for it in range(ROUNDS * 2):
        n = rnd.choice((7616, 1024, 4097, rnd.randrange(1024, 8192)))
        full = torch.randint(-128, 128, (n, 4, 512), dtype=torch.int8, device=dev, generator=same)
        owner = torch.randint(0, 2, (n, 4, 1), device=dev, generator=same)
        own = torch.where(owner == rank, full, 0).to(torch.int8)
        st.wait_stream(torch.cuda.current_stream())
        own.record_stream(st)
        with torch.cuda.stream(st):
            torch.mm(big, big)
            buf[:n].view(torch.int8).copy_(own)
        M._ple_early_reduce(emb, n)
        unused += "_reduce_etp_embeddings" not in emb.__dict__
        x = bf(mine, 4000, H)
        y = ce.start(x)  # layer 0's collectives come in between
        slow()
        torch.cuda.current_stream().wait_stream(st)
        got = emb._reduce_etp_embeddings(buf[:n])
        wrong += (got.view(torch.int8) != full).any()
        if it % 10 == 0:
            wrong += (ce.finish(y) != ar(x)).any()
        else:
            ce.finish(y)
    w = int(wrong)
    print(f"rank {rank}: early n-gram all-reduce, {ROUNDS * 2} rounds: {w} wrong, {unused} not taken", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if fails or w or unused:
        raise SystemExit(1)


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2)
    print("PASS")
