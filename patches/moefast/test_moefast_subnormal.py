"""Extreme logits (gaps of 80..120 between the top logit and the rest): stock topk_softmax produces subnormal
weights here; moefast must still match bitwise. usage: like test_moefast.py, script /k/test_moefast_subnormal.py"""
import sys, json, torch
sys.path.insert(0, "/k"); import moefast as MF; import vllm._custom_ops  # noqa
dev = "cuda"; E, TOPK = 256, 8
def stock(lg):
    M = lg.shape[0]
    w = torch.empty(M, TOPK, device=dev); i = torch.empty(M, TOPK, device=dev, dtype=torch.int32)
    t = torch.empty_like(i)
    torch.ops._moe_C.topk_softmax(w, i, t, lg, True, None, None)
    return w, i
res = {}
for name, gap in (("gap80", 80.0), ("gap88", 88.0), ("gap95", 95.0), ("gap100", 100.0), ("gap120", 120.0)):
    lg = torch.full((4, E), -gap, device=dev)
    lg[:, 0] = 0.0
    lg[1, 1:4] = -1.0
    lg[2, 5:200] = torch.linspace(-gap - 10, -gap + 3, 195, device=dev)
    lg[3, 7] = -0.0; lg[3, 9] = -gap + 2
    lg = lg.to(torch.bfloat16)
    w0, i0 = stock(lg)
    w1, i1, _ = MF.route(None, None, lg, TOPK, True, None)
    res[name] = dict(ids_eq=torch.equal(i0, i1), w_eq=torch.equal(w0, w1),
                     stock_min_w=float(w0[w0 > 0].min()) if (w0 > 0).any() else 0.0,
                     n_subnormal_stock=int(((w0 > 0) & (w0 < 2**-126)).sum()),
                     max_abs_w_diff=float((w0 - w1).abs().max()))
print(json.dumps(res, indent=1))
