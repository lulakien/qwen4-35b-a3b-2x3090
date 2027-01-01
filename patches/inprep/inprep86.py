"""[inprep] One launch for the handful of tiny device-to-device copies a metadata builder makes per decode step
(QWEN4_INPREP=1). Each torch copy_ of 1-12 bytes costs ~1.9 us of GPU time line (launch + gap); five in one kernel cost
about the same as one. Plain byte copies, so the destination buffers hold exactly what the separate copies wrote."""
import os

import torch

from vllm.triton_utils import tl, triton

ENABLED = os.environ.get("QWEN4_INPREP", "0") == "1"
_MAX = 6


@triton.jit
def _seg(d, s, rows, width, ds, ss):
    for r in range(rows):
        for c in range(0, width, 32):
            o = c + tl.arange(0, 32)
            m = o < width
            tl.store(d + r * ds + o, tl.load(s + r * ss + o, mask=m, other=0), mask=m)


_INTS = [f"{n}{i}" for i in range(_MAX) for n in ("r", "w", "p", "q")]


@triton.jit(do_not_specialize=_INTS, do_not_specialize_on_alignment=[f"{n}{i}" for i in range(_MAX) for n in "ds"])
def _copy_kernel(d0, s0, r0, w0, p0, q0, d1, s1, r1, w1, p1, q1, d2, s2, r2, w2, p2, q2,
                 d3, s3, r3, w3, p3, q3, d4, s4, r4, w4, p4, q4, d5, s5, r5, w5, p5, q5):
    pid = tl.program_id(0)
    if pid == 0:
        _seg(d0, s0, r0, w0, p0, q0)
    elif pid == 1:
        _seg(d1, s1, r1, w1, p1, q1)
    elif pid == 2:
        _seg(d2, s2, r2, w2, p2, q2)
    elif pid == 3:
        _seg(d3, s3, r3, w3, p3, q3)
    elif pid == 4:
        _seg(d4, s4, r4, w4, p4, q4)
    else:
        _seg(d5, s5, r5, w5, p5, q5)


def copy_batch(pairs) -> None:
    """dst.copy_(src) for every (dst, src) pair: same shape and dtype, 1-D or 2-D, rows contiguous, no overlaps."""
    args, n = [], 0
    for d, s in pairs:
        ok = (ENABLED and n < _MAX and d.shape == s.shape and d.dtype == s.dtype and d.is_cuda and s.is_cuda
              and 1 <= d.dim() <= 2 and d.numel() > 0 and (d.shape[-1] == 1 or (d.stride(-1) == 1 and s.stride(-1) == 1)))
        if not ok:
            if d.numel() > 0:
                d.copy_(s, non_blocking=True)
            continue
        e = d.element_size()
        rows = d.shape[0] if d.dim() == 2 else 1
        args.append((d, s, rows, d.shape[-1] * e, d.stride(0) * e if rows > 1 else 0, s.stride(0) * e if rows > 1 else 0))
        n += 1
    if not n:
        return
    flat = []
    for i in range(_MAX):
        d, s, *ints = args[i] if i < n else args[0]
        flat += [_ptr(d), _ptr(s), *ints]
    _copy_kernel[(n,)](*flat, num_warps=1)


class _Ptr:
    """int8 pointer argument for Triton (it reads .dtype and .data_ptr() only)."""

    __slots__ = ("p",)
    dtype = torch.int8

    def __init__(self, p):
        self.p = p

    def data_ptr(self):
        return self.p


def _ptr(t: torch.Tensor) -> _Ptr:
    return _Ptr(t.data_ptr())
