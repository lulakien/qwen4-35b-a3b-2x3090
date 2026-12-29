# SPDX-License-Identifier: Apache-2.0
"""[hcsp] Prefill HC kernels for the row-sharded hyper-connection path (QWEN4_POV_HCSP, model.py).

combine_norm_sum: ops/hc.py's _hc_combine_norm_kernel with the pending block output given as two partial sums
(own rows of this rank's partial + the peer's rows from the reduce-scatter). block = bf16(fp32(a) + fp32(b)) is the
all-reduce's rounding, so the result is bit-identical to add_ followed by hc_combine_norm.
up_gate_mix: ops/hc.py's _hc_up_gate_mix_triton_kernel (up GEMM + sigmoid gate + mean in one launch, stock only on
sm_90) on sm_86, fed with bf16 weights (w8dense: the dequantized copy) and writing into a given buffer.
"""
import torch

from vllm.models.qwen4_exp.nvidia.ops import hc as _hc
from vllm.triton_utils import tl, triton


@triton.jit
def _combine_norm_sum_kernel(
    a_ptr, b_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
    stride_a, stride_b, stride_res, stride_inj, stride_out, stride_y,
    HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
) -> None:
    NUM_TILES: tl.constexpr = triton.next_power_of_2(triton.cdiv(HC_DIM, BLOCK_SIZE))
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_hc = tl.arange(0, HC)
    tile_ids = tl.arange(0, NUM_TILES)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    w_offs = offs_inner if W_SHARED else offs
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc)
    a = tl.load(a_ptr + row * stride_a + offs_inner, mask_inner, other=0.0)
    b = tl.load(b_ptr + row * stride_b + offs_inner, mask_inner, other=0.0)
    block = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)  # the all-reduce's rounding
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    block = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    out = (res.to(tl.float32) + block).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
    out = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(tl.sum(out * out, axis=1), axis=0) / HC_DIM + EPS)
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def combine_norm_sum(residual, a, b, injection, norm_weight, eps, hc_count):
    n, dim = residual.shape
    hc_dim = dim // hc_count
    assert a.shape == b.shape == (n, hc_dim) and injection.shape == (n, hc_count) and hc_count == 4
    assert residual.stride(1) == a.stride(1) == b.stride(1) == injection.stride(1) == 1
    out, y = residual.new_empty(residual.shape), residual.new_empty(residual.shape)
    _combine_norm_sum_kernel[(n * hc_count,)](
        a, b, residual, injection, norm_weight, out, y,
        a.stride(0), b.stride(0), residual.stride(0), injection.stride(0), out.stride(0), y.stride(0),
        hc_dim, hc_count, W_SHARED=norm_weight.numel() == hc_dim, EPS=eps, BLOCK_SIZE=512,
    )
    return out, y


def up_gate_mix(lowrank, xn, w_up, out, block_m=128, block_n=128, block_k=32, num_warps=8, num_stages=4):
    """bf16(F.linear(lowrank, w_up)) -> sigmoid gate -> mean over the 4 streams of xn, into out (contiguous)."""
    assert out.is_contiguous() and w_up.dtype == torch.bfloat16
    hidden = xn.shape[1] // 4
    _hc._hc_up_gate_mix_triton_kernel[(triton.cdiv(xn.shape[0], block_m) * (xn.shape[1] // block_n),)](
        lowrank, w_up, xn, out, xn.shape[0], *lowrank.stride(), *w_up.stride(), *xn.stride(),
        hidden, lowrank.shape[1], 4, block_m, block_n, block_k, num_warps=num_warps, num_stages=num_stages,
    )
    return out


def mm_rows(x, w, max_rows=2048):
    """x @ w^T; above max_rows in equal row chunks: cuBLAS picks a ~1.5x slower kernel for the 272-wide HC down GEMM
    there (dev/mb1.py: 127 us at 2,048 rows, 213 us at 2,304)."""
    n = x.shape[0]
    if n <= max_rows:
        return torch.mm(x, w.t())
    out = x.new_empty(n, w.shape[0])
    step = -(-n // -(-n // max_rows))
    step += -step % 64
    for a in range(0, n, step):
        torch.mm(x[a:a + step], w.t(), out=out[a:a + step])
    return out


@triton.jit
def _moe_sum_shared_kernel(
    r_ptr, s_ptr, g_ptr, o_ptr, stride_s, stride_g, stride_o,
    TOPK: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        acc += tl.load(r_ptr + (row * TOPK + k) * H + cols).to(tl.float32)
    gate = tl.sigmoid(tl.load(g_ptr + row * stride_g).to(tl.float32))
    acc += gate * tl.load(s_ptr + row * stride_s + cols).to(tl.float32)
    tl.store(o_ptr + row * stride_o + cols, acc.to(tl.bfloat16))


def moe_sum_shared(routed, shared, gate, out, block=512, num_warps=4):
    """out = sum_k routed[:, k] + sigmoid(gate) * shared: ops.moe_sum, the shared expert's gate and the add of the
    two in one pass, fp32 throughout (the unfused path rounds each of the three to bf16)."""
    m, topk, h = routed.shape
    assert routed.is_contiguous() and h % block == 0 and shared.shape == out.shape == (m, h) and gate.shape == (m, 1)
    _moe_sum_shared_kernel[(m, h // block)](
        routed, shared, gate, out, shared.stride(0), gate.stride(0), out.stride(0),
        TOPK=topk, H=h, BLOCK=block, num_warps=num_warps,
    )
    return out
