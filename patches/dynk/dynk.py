"""[dynk] How many drafts the target verifies, chosen per step from the drafter's own confidence (QWEN4_DYNK=1).

The drafter always proposes all K drafts. Right after drafting, the GPU turns the drafter's selector scores into survival
probabilities S_j = P(drafts 1..j are all accepted) and picks one width W <= K for the whole batch; both tensor-parallel
ranks take rank 0's choice. The next target step then verifies W drafts per request with a CUDA graph captured for W + 1
tokens per request. The scheduler still schedules K; drafts past W come back to it as rejected, which it already handles.

Why this does not wait for the GPU: the runner launches a step's ~60 small input-preparation kernels before the graph. They
read the batch layout (query_start_loc) from device memory, so the width can be chosen on the GPU by the first of them
while the host has already enqueued the rest. The host needs W only to pick the graph, reads it from pinned memory, and
launches the graph while the GPU is still busy with the preparation kernels (~0.1 ms).

Why this does not bias sampling: whether draft j is verified depends only on selector scores of positions <= j, which are
functions of the context and of drafts 1..j-1, never of draft j itself or of any target output for these drafts (a
stopping rule). `choose` therefore walks the widths upward and stops at the first step not worth it; picking the best
width by looking at all K confidences would let the value of draft j influence whether it gets verified.
"""
import ctypes
import os
import time

import numpy as np
import torch

from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENABLED = os.environ.get("QWEN4_DYNK", "0") == "1"
WIDTHS = sorted({int(x) for x in os.environ.get("QWEN4_DYNK_WIDTHS", "2,3,5").replace("+", ",").split(",") if x})
MAX_REQS = int(os.environ.get("QWEN4_DYNK_MAX_REQS", "4"))  # larger batches always verify K drafts
# logit of P(draft j accepted | 1..j-1 accepted) = slope * logit(top candidate's probability) + bias_j
COEF = [float(x) for x in os.environ.get("QWEN4_DYNK_COEF", "0.907:-0.329:-0.365:-0.379:-0.299:-0.300:-0.322:-0.215").split(":")]
# go past width w if the mean over requests of S_{w+1} is at least this; one value per extra width,
# "/"-separated lists for 1, 2, 3, ... running requests (the last one also serves larger batches)
THR = [[float(y) for y in x.split(":")] for x in os.environ.get(
    "QWEN4_DYNK_THR", "0.128:0.16:0.128/0.16:0.2:0.2/0.194:0.338:0.214/0.228:0.475:0.228").split("/")]
CTL = os.environ.get("QWEN4_DYNK_CTL", "")  # test only: control file, see _read_ctl

CHECK = None  # test only: compare the device-made batch layout with the host-made one (bench/dynk_check.py)
if os.environ.get("QWEN4_DYNK_CHECK"):
    from vllm.v1.worker.gpu.dynk_check import check as CHECK


@triton.jit
def _survival_kernel(scores, idx_mapping, temperature, coef, out, top_k: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    """out[slot, j] = P(drafts 1..j+1 accepted), from the candidate scores the drafter sampled from (row = batch row)"""
    row = tl.program_id(0)
    slot = tl.load(idx_mapping + row)
    if slot < 0:
        return
    temp = tl.load(temperature + slot).to(tl.float32)
    temp = tl.where(temp > 0.0, temp, 1.0)
    o = tl.arange(0, BK)
    slope = tl.load(coef)
    surv = 1.0
    for j in tl.static_range(K):
        s = tl.load(scores + (row * K + j) * top_k + o, mask=o < top_k, other=float("-inf")).to(tl.float32) / temp
        m = tl.max(s, axis=0)
        rest = tl.sum(tl.where(s == m, 0.0, tl.exp(s - m)), axis=0) + tl.sum((s == m).to(tl.float32), axis=0) - 1.0
        f = tl.minimum(tl.maximum(-tl.log(rest), -40.0), 40.0)
        surv = surv * tl.sigmoid(slope * f + tl.load(coef + 1 + j))
        tl.store(out + slot * K + j, surv)


@triton.jit
def _choose_kernel(surv, idx_mapping, widths, thr, dec, n, forced, is_owner, K: tl.constexpr, NW: tl.constexpr):
    """dec[0] = index of the chosen width on the owning rank, 0 on the other (they are added up by an all-reduce)"""
    w = 0
    go = tl.full((), 1, tl.int1)
    for a in tl.static_range(NW - 1):
        w_a = tl.load(widths + a)
        s = 0.0
        for r in range(n):
            s += tl.load(surv + tl.load(idx_mapping + r) * K + w_a)
        go = go & (s >= tl.load(thr + a) * n)
        w = tl.where(go, a + 1, w)
    w = tl.where(forced >= 0, forced, w)
    tl.store(dec, tl.where(is_owner != 0, w.to(tl.float32), 0.0))
    for i in range(1, 4):
        tl.store(dec + i, 0.0)


@triton.jit
def _layout_kernel(dec, widths, qsl, cu_num_logits, is_padding, flag, n, max_reqs, pad_tokens, seq, BLOCK: tl.constexpr):
    """uniform batch layout for the chosen width, then the width for the host as one aligned word: seq * 16 + index"""
    w = tl.load(dec).to(tl.int32)
    q = tl.load(widths + w) + 1
    for i in range(0, max_reqs + 1, BLOCK):
        o = i + tl.arange(0, BLOCK)
        v = tl.minimum(o, n) * q
        tl.store(qsl + o, v, mask=o < max_reqs + 1)
        tl.store(cu_num_logits + o, v, mask=o < n + 1)
    for i in range(0, pad_tokens, BLOCK):
        o = i + tl.arange(0, BLOCK)
        tl.store(is_padding + o, o >= n * q, mask=o < pad_tokens)
    tl.store(flag, seq * 16 + w)


class LateWidth:
    def __init__(self, num_drafts: int, max_num_reqs: int, device: torch.device):
        self.K, self.max_num_reqs, self.device = num_drafts, max_num_reqs, device
        self.widths = [w for w in WIDTHS if 0 < w < num_drafts] + [num_drafts]
        self.max_reqs = min(MAX_REQS, max_num_reqs)
        nw = len(self.widths)
        assert nw <= 16 and len(COEF) == num_drafts + 1 and all(len(t) == nw - 1 for t in THR), (self.widths, COEF, THR)
        self.widths_gpu = torch.tensor(self.widths, dtype=torch.int32, device=device)
        self.coef = torch.tensor(COEF, dtype=torch.float32, device=device)
        self.thr = [torch.tensor(t, dtype=torch.float32, device=device) for t in THR]
        self.surv = torch.ones((max_num_reqs, num_drafts), dtype=torch.float32, device=device)
        self.dec = torch.zeros(4, dtype=torch.float32, device=device)
        self.cu_num_logits = torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device)
        self.flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.flag_np = self.flag.numpy()
        self.tp = get_tp_group()
        self.seq = 0
        self.hist = np.zeros(nw, dtype=np.int64)
        self.active, self.forced, self.rng = True, -1, np.random.default_rng(0)
        self.ctl_time, self.checking, self.log_name, self.log, self.prev = 0, False, "", [], None  # test only
        self.slack_set = False
        logger.info("[dynk] widths %s for up to %d requests, thresholds %s", self.widths, self.max_reqs, THR)

    def query_lens(self, lens: dict[int, int]) -> dict[int, int]:
        """uniform decode query lengths to capture graphs for -> most requests"""
        return {**{w + 1: self.max_reqs for w in self.widths[:-1]}, **lens}

    def after_draft(self, scores: torch.Tensor, idx_mapping: torch.Tensor, temperature: torch.Tensor) -> None:
        if not self.active:
            return
        n, top_k = idx_mapping.shape[0], scores.shape[-1]
        _survival_kernel[(n,)](scores, idx_mapping, temperature, self.coef, self.surv, top_k=top_k, K=self.K,
                               BK=triton.next_power_of_2(top_k), num_warps=1)

    def launch_choice(self, idx_mapping: torch.Tensor, query_start_loc: torch.Tensor, is_padding: torch.Tensor) -> None:
        """Enqueue the choice; writes query_start_loc, cu_num_logits and is_padding for the chosen width."""
        n = idx_mapping.shape[0]
        self.seq = (self.seq + 1) & 0x3FFFFFF
        forced = self.forced if self.forced != -2 else int(self.rng.integers(len(self.widths)))
        _choose_kernel[(1,)](self.surv, idx_mapping, self.widths_gpu, self.thr[min(n, len(self.thr)) - 1], self.dec, n,
                             forced, int(self.tp.rank_in_group == 0), K=self.K, NW=len(self.widths), num_warps=1)
        dec = self.tp.all_reduce(self.dec) if self.tp.world_size > 1 else self.dec
        _layout_kernel[(1,)](dec, self.widths_gpu, query_start_loc, self.cu_num_logits, is_padding, self.flag, n,
                             query_start_loc.shape[0] - 1, is_padding.shape[0], self.seq, BLOCK=64, num_warps=1)

    def warmup(self, scores: torch.Tensor, temperature: torch.Tensor, input_buffers) -> None:
        """Compile the kernels before the first request."""
        idx = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.after_draft(scores[:1], idx, temperature)
        self.launch_choice(idx, input_buffers.query_start_loc, input_buffers.is_padding[: self.K + 1])
        torch.cuda.synchronize(self.device)
        self.surv.fill_(1.0)

    def _read_ctl(self) -> None:
        """Test only. File content, change it only while the server is idle: "off" = stock path; a width = always that
        one; "r" = random widths; "rc" = random widths + host/device input comparison; "t a:b/c:d" = the policy with these
        thresholds; empty = the policy. A second word "log=NAME" saves the scores and accepted counts of every step."""
        t = os.stat(CTL).st_mtime_ns
        if t == self.ctl_time:
            return
        self.ctl_time = t
        if self.log and self.tp.rank_in_group == 0:
            np.savez(os.path.join(os.path.dirname(CTL), self.log_name), scores=torch.cat([x[0] for x in self.log]).cpu().numpy(),
                     num_sampled=torch.cat([x[1] for x in self.log]).cpu().numpy(), slot=np.concatenate([x[2] for x in self.log]),
                     width=np.concatenate([x[3] for x in self.log]), hist=self.hist)
        self.log, self.prev, self.log_name = [], None, ""
        self.hist[:] = 0
        words = open(CTL).read().split()
        self.log_name = next((w[4:] for w in words if w.startswith("log=")), "")
        words = [w for w in words if not w.startswith("log=")]
        mode = words[0] if words else ""
        self.active, self.checking = mode != "off", mode == "rc"
        self.forced = -2 if mode in ("r", "rc") else self.widths.index(int(mode)) if mode.isdigit() else -1
        if mode == "t":
            self.thr = [torch.tensor([float(y) for y in x.split(":")], dtype=torch.float32, device=self.device)
                        for x in words[1].split("/")]
        logger.info("[dynk] control: %r", " ".join(words))

    def record(self, scores: torch.Tensor, idx_mapping_np: np.ndarray, num_sampled: torch.Tensor, width: np.ndarray | None) -> None:
        """Test only: pair the previous step's scores (which judged the drafts just verified) with the accepted count."""
        n = len(idx_mapping_np)
        if self.prev is not None and width is not None and np.array_equal(self.prev[1], idx_mapping_np):
            self.log.append((self.prev[0], num_sampled.clone(), idx_mapping_np.copy(), np.asarray(width).copy()))
        self.prev = (scores.sort(dim=-1, descending=True).values.to(torch.float32), idx_mapping_np.copy())

    def wait(self) -> int:
        """The chosen width. Sleeps in short steps so the output thread can take the GIL."""
        if not self.slack_set:  # default timer slack would turn every short sleep into ~60 us
            ctypes.CDLL(None).prctl(29, 1000, 0, 0, 0)  # PR_SET_TIMERSLACK, this thread, 1 us
            self.slack_set = True
        flag, seq, t0 = self.flag_np, self.seq, None
        while (v := int(flag[0])) >> 4 != seq:
            time.sleep(5e-6)
            if t0 is None:
                t0 = time.monotonic()
            elif time.monotonic() - t0 > 120:
                raise RuntimeError("[dynk] the GPU did not report a width for 120 s")
        self.hist[v & 15] += 1
        if (total := int(self.hist.sum())) % 20000 == 0:
            logger.info("[dynk] steps per width %s: %s", self.widths, (self.hist / total).round(3).tolist())
        return self.widths[v & 15]
