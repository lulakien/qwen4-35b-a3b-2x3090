"""Standalone test of the three dynk kernels against numpy, one GPU:
docker run --rm --gpus device=0 -v $PWD/patches/dynk:/t -v ~/.cache/qwen4-w4a16:/root/.cache -e TRITON_CACHE_DIR=/root/.cache/triton \
  -v $PWD/patches/dynk/dynk.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/dynk.py --entrypoint python3 IMAGE /t/test_dynk.py"""
import os, time
os.environ.setdefault("QWEN4_DYNK_WIDTHS", "2,3,5")
os.environ.setdefault("QWEN4_DYNK_COEF", "0.6:0.1:-0.1:-0.2:-0.3:-0.3:-0.4:-0.5")
os.environ.setdefault("QWEN4_DYNK_THR", "0.5:0.3:0.2/0.4:0.25:0.1")
import numpy as np, torch
import vllm.v1.worker.gpu.dynk as D


class TP: world_size, rank_in_group = 1, 0
D.get_tp_group = lambda: TP
dev, K, M = torch.device("cuda"), 7, 8
d = D.LateWidth(K, M, dev)
rng = np.random.default_rng(0)
qsl, pad = torch.zeros(M + 1, dtype=torch.int32, device=dev), torch.zeros(8 * M, dtype=torch.bool, device=dev)
coef, worst, lat = np.array(D.COEF), 0.0, []
for it in range(400):
    n = int(rng.integers(1, 5))
    slots = rng.permutation(M)[:n]
    sc = rng.normal(0, rng.choice([0.5, 4, 20, 60]), (n, K, 16)).astype(np.float32)
    if it % 7 == 0: sc[0, 2, 1:] = -np.inf           # one candidate only
    if it % 11 == 0: sc[0, 1, :2] = sc[0, 1].max()   # tie for the top
    T = rng.choice([0.0, 0.6, 1.0], M).astype(np.float32)
    t = np.where(T[slots] > 0, T[slots], 1)[:, None, None]
    s = np.sort(sc / t, axis=-1)[..., ::-1].astype(np.float64)
    with np.errstate(divide="ignore", over="ignore"):
        f = np.clip(-np.log(np.exp(s[..., 1:] - s[..., :1]).sum(-1)), -40, 40)
    S = np.cumprod(1 / (1 + np.exp(-(coef[0] * f + coef[1:]))), axis=1)
    idx = torch.tensor(slots, dtype=torch.int64, device=dev)
    d.after_draft(torch.tensor(sc, device=dev), idx, torch.tensor(T, device=dev))
    got = d.surv[idx].cpu().numpy(); worst = max(worst, np.abs(got - S).max())
    perm = rng.permutation(n)                          # the next step may order its rows differently
    thr = D.THR[min(n, len(D.THR)) - 1]
    d.launch_choice(idx[torch.tensor(perm, device=dev)], qsl, pad[:n * 8])
    t0 = time.perf_counter(); W = d.wait(); lat.append(time.perf_counter() - t0)
    want = d.widths[0]
    for a in range(len(d.widths) - 1):
        m = got[:, d.widths[a]].astype(np.float64).sum()
        if abs(m - thr[a] * n) < 1e-5: want = None; break
        if m < thr[a] * n: break
        want = d.widths[a + 1]
    assert want is None or W == want, (W, want)
    q = W + 1; exp = np.minimum(np.arange(M + 1), n) * q
    assert (qsl.cpu().numpy() == exp).all() and (d.cu_num_logits[:n + 1].cpu().numpy() == exp[:n + 1]).all()
    assert (pad[:n * 8].cpu().numpy() == (np.arange(n * 8) >= n * q)).all()
assert worst < 5e-4, worst  # tl.exp is an approximation; the choice itself is compared on the device values
print("OK 400 cases, survival max error %.1e, widths %s, wait median %.0f us" % (worst, dict(zip(d.widths, d.hist.tolist())), 1e6 * np.median(lat)))
