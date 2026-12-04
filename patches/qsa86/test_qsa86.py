#!/usr/bin/env python3
"""Check the patches/qsa86/qsa.py overlay end to end on sm_86.

Run with the overlay mounted over the image's ops/qsa.py and QWEN4_QSA86=1:

  docker run --rm --gpus '"device=1"' --entrypoint python3 \
    -v $PWD/patches/qsa86:/k \
    -v $PWD/patches/qsa86/qsa.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py:ro \
    -e QWEN4_QSA86=1 IMAGE /k/test_qsa86.py

It asserts the dispatch table, then checks that the wrapper (now on the sm_86
table) is bit-identical to an explicit (16, 1, 4) launch and times both.
"""

import sys

import torch

sys.path.insert(0, "/k")

import bench_qsa as B  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops import qsa as Q  # noqa: E402

# (rows, use_prefill_config) -> expected (block_n, num_warps, num_tiles, num_splits)
CASES = {
    (1, False): (32, 4, 65, 64),
    (4, False): (32, 4, 65, 64),
    (5, False): (16, 4, 129, 32),
    (16, False): (16, 4, 129, 32),
    (24, False): (16, 4, 129, 32),
    (300, True): (64, 2, 33, 4),
    (600, False): (64, 2, 33, 1),
    (1088, True): (16, 4, 129, 1),
    (2048, True): (16, 4, 129, 1),
    (4096, True): (16, 4, 129, 1),
}


def compare_stock(path: str) -> None:
    """With the overlay off, every dispatch decision must equal the image's."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("qsa_stock_ref", path)
    stock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock)
    n = 0
    for rows in range(1, 8193):
        for prefill in (False, True):
            for fp8 in (False, True):
                for kv_heads in (1, 2):
                    a = stock._select_config(rows, kv_heads, prefill, B.WIDTH, fp8)
                    b = Q._select_config(rows, kv_heads, prefill, B.WIDTH, fp8)
                    assert a == b, (rows, kv_heads, prefill, fp8, a, b)
                    n += 1
    print(f"stock-equivalence: {n} (rows, kv_heads, prefill, fp8) cases identical")


def main() -> int:
    import fcntl

    try:
        fh = open("/tmp/qwen4-gpu.lock", "r")
    except FileNotFoundError:
        fh = open("/tmp/qwen4-gpu.lock", "w")
    fcntl.flock(fh, fcntl.LOCK_EX)
    print("cap", torch.cuda.get_device_capability(), "_is_sm86", Q._is_sm86())
    if len(sys.argv) > 2 and sys.argv[1] == "--compare":
        assert not Q._is_sm86(), "run the comparison with QWEN4_QSA86 unset"
        compare_stock(sys.argv[2])
        return 0
    assert Q._is_sm86(), "QWEN4_QSA86 overlay not active"
    bad = 0
    for (rows, prefill), want in CASES.items():
        got = tuple(Q._select_config(rows, 1, prefill, B.WIDTH, False))
        ok = got == want
        bad += not ok
        print(f"  rows={rows:>5} prefill={int(prefill)} got={got} want={want} {'ok' if ok else 'MISMATCH'}")
    assert not bad, f"{bad} dispatch mismatches"

    t = B.build(1088, 16384)
    ref = B.torch_ref(t, 8)
    # wrapper now dispatches through the overlaid table -> (16, 1, 4)
    B.wrapper_fn(t, True)()
    torch.cuda.synchronize()
    got = t["out"].clone()
    t["out"].zero_()
    knobs = (16, 4, 1, 2, 2)
    assert tuple(Q._select_config(1088, 1, True, B.WIDTH, False))[:2] == (16, 4)
    full, _kern, _merge, _splits = B.make_launch(t, *knobs)
    full()
    torch.cuda.synchronize()
    explicit = t["out"].clone()
    print("wrapper == explicit (16/4/1):", torch.equal(got, explicit))
    print("wrapper vs fp32 ref:", B.cmp(got[:8], ref))
    w = B.bench_many([B.wrapper_fn(t, True)], iters=20, reps=1)[0]
    e = B.bench_many([full], iters=20, reps=1)[0]
    print(f"wrapper median {w['med_ms']*1e3:.1f}us   explicit (16/4/1) median {e['med_ms']*1e3:.1f}us")
    assert torch.equal(got, explicit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
