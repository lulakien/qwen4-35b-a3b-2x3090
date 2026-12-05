"""Probe: how fast is the fused HC mix when its int8 weights are already in L2, and can a concurrent prefetch kernel
(stand-in for "prefetch during the all-reduce") get them there? Run inside the image with /skinny86 and /hcfuse.

  graph of 64 mixes, weights rotated over C copies (C=8: 35 MB > 6 MB L2 -> cold; C=1 -> warm)
  'pf': before each mix, a side-stream kernel reads the next mix's weights (wd+wu) while the main stream runs a
        ~8 us busy-wait (stand-in for the AR), then the mix runs.
"""
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hcfuse_bench import F, HC, NI, graph_time, random_weights  # noqa: E402


@triton.jit
def _touch(p, n, out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        o = off + tl.arange(0, BLOCK)
        acc += tl.load(p + o, mask=o < n, other=0, eviction_policy="evict_last").to(tl.int32)
    tl.store(out + pid * BLOCK + tl.arange(0, BLOCK), acc)


@triton.jit
def _spin(out, cycles):
    t0 = tl.extra.cuda.globaltimer()
    x = 0
    while tl.extra.cuda.globaltimer() - t0 < cycles:
        x += 1
    tl.store(out, x)


def main():
    torch.manual_seed(0)
    C = 8
    ws = random_weights(C)
    sink = torch.empty(64 * 1024, dtype=torch.int32, device="cuda")
    spin = torch.empty(1, dtype=torch.int64, device="cuda")
    side = torch.cuda.Stream()
    for m in (1, 3, 8):
        xn = torch.randn(m, HC * 2048, device="cuda").bfloat16()
        cold = graph_time(lambda j: F.hc_mix(xn, *ws[j % C][:4], HC, 256, NI), 64)
        warm = graph_time(lambda j: F.hc_mix(xn, *ws[0][:4], HC, 256, NI), 64)
        base = graph_time(lambda j: (_spin[(1,)](spin, 8000), F.hc_mix(xn, *ws[j % C][:4], HC, 256, NI)), 32)

        def with_pf(j):
            w = ws[j % C]
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                for t in (w[0], w[2]):
                    flat = t.view(-1).view(torch.int32)
                    _touch[(64,)](flat, flat.numel(), sink, BLOCK=256)
            _spin[(1,)](spin, 8000)
            cur.wait_stream(side)
            F.hc_mix(xn, *w[:4], HC, 256, NI)

        pf = graph_time(with_pf, 32)
        print(f"M={m}: cold {cold:.2f} us  warm(L2) {warm:.2f} us  | spin8us+mix {base:.2f}  "
              f"spin8us||prefetch+mix {pf:.2f}  (gain {base - pf:.2f} us/mix)", flush=True)


if __name__ == "__main__":
    main()
