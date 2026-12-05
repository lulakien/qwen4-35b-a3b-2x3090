"""[pov-split] QSA sparse prefill attention run per query-row range through the _POV_ROWS hook (as the pov
overlay's QWEN4_POV_ATTN_SPLIT_QSA drives it) vs one call: bitwise equality, the callback order, and the
time of both. The kernel is per row and the sm_86 prefill table runs one split at these row counts.

usage (in the vLLM image, 1 GPU):
  docker run --rm --gpus '"device=0"' --entrypoint python3 -v $PWD/patches/qsa86:/k:ro -e QWEN4_QSA86=1 \
    -v $PWD/patches/qsa86/qsa.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py:ro \
    IMAGE /k/test_pov_rows.py
"""
import json
import sys

import torch

sys.path.insert(0, "/k")
import bench_qsa as B  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q  # noqa: E402


def bounds_for(n: int, parts: int):
    step = -(-n // parts)
    step += -step % 64
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def run(t, plan=None):
    t["out"].zero_()
    Q._POV_ROWS = plan
    try:
        B.wrapper_fn(t, True)()
    finally:
        left = Q._POV_ROWS
        Q._POV_ROWS = None
    return t["out"].clone(), left


def main() -> int:
    assert Q._is_sm86(), "QWEN4_QSA86 overlay not active"
    ok = True
    for rows, ctx, parts in ((7616, 16384, 2), (7616, 65536, 2), (3808, 16384, 2), (7616, 16384, 3)):
        t = B.build(rows, ctx)
        ref, _ = run(t)
        bounds = bounds_for(rows, parts)
        seen = []
        got, left = run(t, (rows, bounds, lambda a, b: seen.append((a, b))))
        again, _ = run(t, (rows, bounds, lambda a, b: None))
        # a plan for another row count must not fire
        other, left2 = run(t, (rows + 1, bounds, lambda a, b: seen.append(("bad", a, b))))
        torch.cuda.synchronize()
        r = {"rows": rows, "ctx": ctx, "bounds": bounds, "callbacks": seen, "consumed": left is None,
             "bitwise": torch.equal(got, ref), "deterministic": torch.equal(got, again),
             "other_rows_untouched": left2 is not None and torch.equal(other, ref), **B.cmp(got, ref)}
        ok &= (r["bitwise"] and r["deterministic"] and r["consumed"] and seen == bounds
               and r["other_rows_untouched"])
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for name, plan in (("one_call", None), ("split", (rows, bounds, lambda a, b: None))):
            for _ in range(2):
                run(t, plan)
            torch.cuda.synchronize()
            s.record()
            for _ in range(5):
                run(t, plan)
            e.record()
            torch.cuda.synchronize()
            r[name + "_ms"] = round(s.elapsed_time(e) / 5, 3)
        print(json.dumps(r))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
