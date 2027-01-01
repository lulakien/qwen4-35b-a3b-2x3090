"""L2 preload of the next GEMV's weights from the kernel that runs before it (QWEN4_L2PF, see README / FINDINGS).

`pf_role` issues one `prefetch.global.L2` per 128-byte line (PTX ISA 9.7.10.16) of its share of [p, p + n): nothing is
loaded into registers and nothing waits for the lines, so it is a hint only and can never change a result. Addresses
are clamped to the range. Hosts call it either from extra CTAs or at the end of their own CTAs ("tail").
"""
import logging
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _pf_line(ptrs):
    tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.b32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _nsleep(ns):
    tl.inline_asm_elementwise("nanosleep.u32 $1; mov.b32 $0, 0;", "=r,r", [ns], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def pf_role(i, ni, p, n, LINES: tl.constexpr):
    """Share i of ni of the lines of [p, p + n) (p: int8 pointer, n: bytes > 0)."""
    o = tl.arange(0, LINES) * 128
    last = n - 1
    for base in range(i * (LINES * 128), n, ni * (LINES * 128)):
        _pf_line(p + tl.minimum(base + o, last))


def spec() -> dict:
    """QWEN4_L2PF="site:MB+site:MB": bytes to preload per site, e.g. "gate:1+gdnout:2"; empty or 0 = off."""
    out = {}
    for part in os.environ.get("QWEN4_L2PF", "").split("+"):
        if ":" in part:
            k, v = part.split(":")
            if float(v) > 0:
                out[k.strip()] = int(float(v) * (1 << 20)) // 128 * 128
    return out


# ---- which GEMV comes next ------------------------------------------------------------------------------------------
# Only weights somebody tagged with a site name are ever preloaded. A host that does not know its successor calls
# expect(key); the next skinny GEMV on a tagged weight (saw(), from skinny86.skinny_gemm) is recorded for that key, and
# hint(key) returns it from the next call on. Warm-up runs fill the table before CUDA graph capture, and in decode the
# order is fixed. A stale entry costs bandwidth only; entries keep the weights alive.
SPEC = spec()
_KIND: dict = {}
_NEXT: dict = {}
_WAIT = None


def tag(w, site: str) -> None:
    if site in SPEC:
        _KIND[w.data_ptr()] = site


def expect(key) -> None:
    global _WAIT
    _WAIT = key


def saw(w) -> None:
    global _WAIT
    if _WAIT is not None and (site := _KIND.get(w.data_ptr())) is not None and w.is_contiguous():
        _NEXT[_WAIT] = w.view(-1).view(torch.int8)[:SPEC[site]]
        _WAIT = None


def hint(key):
    w = _NEXT.get(key)
    if w is not None:
        once("router gate preloaded by the HC mix")
    return w


_SAID: set = set()


def once(what: str) -> None:
    """One log line per site the first time it is really used, so a server log shows which preloads are live."""
    if what not in _SAID:
        _SAID.add(what)
        logging.getLogger("vllm.l2pf").warning("[l2pf] %s", what)
