import json
import torch
import vllm._custom_ops  # noqa
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices, prepare_chunk_offsets
dev = torch.device("cuda:0"); torch.cuda.set_device(dev); torch.manual_seed(0)
H, HV, KD, VD = 16, 32, 128, 128
def rep(name, fn, iters=20):
    fn(); torch.cuda.synchronize()
    outs = []
    for _ in range(iters):
        o = fn()
        if not isinstance(o, (tuple, list)):
            o = (o,)
        outs.append(tuple(x.clone() for x in o))
    torch.cuda.synchronize()
    eq, md = True, 0.0
    for o in outs[1:]:
        for a, b in zip(outs[0], o):
            eq = eq and torch.equal(a, b)
            md = max(md, (a.float()-b.float()).abs().max().item())
    print(json.dumps({"op": name, "equal": bool(eq), "maxdiff": float(md)}), flush=True)
for T in (8, 12, 28, 1024):
    q = torch.nn.functional.normalize(torch.randn(1, T, H, KD, device=dev), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, T, H, KD, device=dev), dim=-1).to(torch.bfloat16)
    v = torch.randn(1, T, HV, VD, device=dev, dtype=torch.bfloat16) * 0.5
    g = torch.nn.functional.logsigmoid(torch.randn(1, T, HV, device=dev) * 2).contiguous()
    beta = torch.rand(1, T, HV, device=dev, dtype=torch.bfloat16).sigmoid()
    st0 = torch.randn(1, HV, VD, KD, device=dev, dtype=torch.float32)
    cu_cpu = torch.tensor([0, T], dtype=torch.int32)
    ci = prepare_chunk_indices(cu_cpu, 64).to(dev); co = prepare_chunk_offsets(cu_cpu, 64).to(dev)
    cu = cu_cpu.to(dev)
    def fn(q=q,k=k,v=v,g=g,beta=beta,st0=st0,cu=cu,ci=ci,co=co):
        st = st0.clone()
        o, _ = chunk_gated_delta_rule(q=q,k=k,v=v,g=g,beta=beta,scale=KD**-0.5,
                                      initial_state=st, output_final_state=True,
                                      cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
                                      use_qk_l2norm_in_kernel=False)
        return (o, st)
    rep(f"gdn_prefill_T{T}", fn)
