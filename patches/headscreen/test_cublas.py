"""[headscreen] one GPU: this kernel's full head vs the cuBLAS slices the base build runs (QWEN4_LMHEAD_PIPE plans), and
repeatability of the screened result. usage: test_cublas.py DUMP_DIR MODEL_DIR [rows=32768]"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headscreen as H
from safetensors import safe_open
D, MD = sys.argv[1:3]
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 32768
dev = torch.device("cuda")
mp = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
with safe_open(f"{MD}/{mp['lm_head.weight']}", "pt") as f:
    W = f.get_tensor("lm_head.weight").to(dev)
S = W.shape[0] // 2
Hs = np.memmap(f"{D}/h.bin", dtype=np.int16, mode="r").reshape(-1, 2048)
SMALL, LARGE = [93120, 24832, 6208], [24832] * 4 + [12416, 6208, 6208]
for m in (1, 3, 4, 6, 8, 24, 32):
    n = vals = toks = top = 0
    while n < ROWS // 4:
        x = torch.from_numpy(np.array(Hs[n * 20 % 190000:][:m])).view(torch.bfloat16).to(dev)
        a = torch.cat([H.full_head(x, W[:S]), H.full_head(x, W[S:])], 1)
        lo, out = 0, []
        for sh in range(2):
            lo = sh * S
            for c in SMALL if m <= 4 else LARGE:
                out.append(torch.mm(x, W[lo:lo + c].t())); lo += c
        b = torch.cat(out, 1)
        ka, kb = H.best_keys(a, 20), H.best_keys(b, 20)
        vals += int((a != b).sum()); toks += int(((-ka[:, 0] & 0xFFFFF) != (-kb[:, 0] & 0xFFFFF)).sum()); top += int(((-ka & 0xFFFFF) != (-kb & 0xFFFFF)).any(1).sum())
        n += m
    print(f"{m:2d} rows per call, {n} rows: {vals} of {n * W.shape[0]:.3g} logits differ from cuBLAS, {toks} greedy tokens differ, {top} ordered top-20 id lists differ", flush=True)
s, x = H.Screen(W[:S]), torch.from_numpy(np.array(Hs[7000:7032])).view(torch.bfloat16).to(dev)
k = torch.full((32,), 20, dtype=torch.int32, device=dev)
r = s.local_topk(x, k)
print("500 repeats of one call:", "PASS" if all(torch.equal(r, s.local_topk(x, k)) for _ in range(500)) else "FAIL")
