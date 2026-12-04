# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA sparse attention and cache updates."""

import os
from functools import lru_cache
from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _is_sm120() -> bool:
    """True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table."""
    return current_platform.get_device_capability() == (12, 0)


@triton.jit
def _maybe_dequant(tile):
    if tile.dtype == tl.uint8:
        # e4m3 bytes below sm_89 (no Triton fp8e4nv pointer type): sign to bit
        # 15, exp+mantissa to bits 13..7 gives the fp16 of x * 2^-8. Exact for
        # every finite code; the two NaN codes decode to +-480 after the host
        # scale instead of NaN. Decodes four bytes per 32-bit register: the
        # rotate moves each byte's bits 6..1 to 5..0 and its bit 0 to bit 7 of
        # the byte below, lop3 restores the sign bits, prmt pairs high and low
        # bytes, and the mask clears the sign copy at bit 14 and bits 6..0.
        # pack=4 puts element k in byte k of $2 and half k of ($0, $1), the
        # same lane mapping as Triton's own sm<89 fp8 -> fp16 asm.
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 rot, high;
            shf.r.wrap.b32 rot, $2, $2, 1;
            lop3.b32 high, $2, rot, 0x80808080, 0xE4;
            prmt.b32 $0, rot, high, 0x5043;
            prmt.b32 $1, rot, high, 0x7261;
            and.b32 $0, $0, 0xBF80BF80;
            and.b32 $1, $1, 0xBF80BF80;
            }
            """,
            constraints="=r,=r,r",
            args=[tile],
            dtype=tl.float16,
            is_pure=True,
            pack=4,
        )
    elif tile.dtype == tl.float8e4nv:
        return tile.to(tl.float16)
    else:
        return tile


@lru_cache(maxsize=1)
def _is_sm80() -> bool:
    """True on sm_80 (A100/A30): selects the wide FP8 byte-decode tiles."""
    return current_platform.get_device_capability() == (8, 0)


@lru_cache(maxsize=1)
def _is_sm90() -> bool:
    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""
    return current_platform.get_device_capability() == (9, 0)


@lru_cache(maxsize=1)
def _is_sm100() -> bool:
    """True on sm_100 (B200/GB200): selects the sm_100 tuning table."""
    return current_platform.get_device_capability() == (10, 0)


@lru_cache(maxsize=1)
def _is_sm86() -> bool:
    """True on sm_86 (RTX 3090 class) with the opt-in table enabled."""
    return (
        os.environ.get("QWEN4_QSA86", "0") == "1"
        and current_platform.get_device_capability() == (8, 6)
    )


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    # Below sm_89 (raw e4m3 bytes) there is no FP8 MMA: upcast Q to fp16 once.
    if query.dtype == tl.uint8:
        query = _maybe_dequant(query)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            # HiSparse encodes rows using the backing block stride, including padding.
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        # FP8 Q and K go to tl.dot as is: sm_89/sm_120 run an FP8 mma.sync;
        # sm_90/sm_100 have FP8 MMAs only via wgmma/tcgen05, whose tiles are
        # larger than BLOCK_M here, so Triton upcasts both to fp16 (exact).
        # Below sm_89, dequant K to fp16 to match the upcast Q.
        if keys.dtype != query.dtype:
            keys = _maybe_dequant(keys)
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
        # softmax) so fp16 has the range, its wider mantissa is more
        # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
        values = _maybe_dequant(values)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _select_sm120_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) retuned on sm_120 (RTX PRO 6000
    Blackwell), split by cache dtype: bf16 and fp8 favour different configs on
    sm_120, most visibly on the large-prefill region. Each entry is the fastest
    config that stays correct on its own path; the main win is more warps.
    """
    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8
        if base_programs <= 32:
            return 128, 8, 4
        if base_programs <= 64:
            return 64, 8, 4
        if base_programs <= 128:
            return 32, 4, 4
        if base_programs <= 256:
            return 128, 4, 4
        if base_programs <= 512:
            return 64, 4, 4
        return 32, 2, 1
    # bf16 K/V cache.
    if base_programs > 2048:
        return 64, 2, 2
    if base_programs <= 24:
        return 64, 64, 8
    if base_programs <= 64:
        return 64, 8, 8
    if base_programs <= 128:
        return 32, 8, 8
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 32, 4, 1


def _select_sm90_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) tuned on sm_90 (H20)."""
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8:
        if base_programs <= 24:
            return 64, 64, 2
        if base_programs <= 32:
            return 32, 16, 1
        if base_programs <= 64:
            return 32, 8, 1
        if base_programs <= 128:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        return 32, 4, 1
    if base_programs <= 32:
        return 64, 64, 2
    if base_programs <= 64:
        return 32, 16, 1
    if base_programs <= 256:
        return 32, 8, 1
    return 32, 4, 1


def _select_sm100_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) for sm_100 (B200/GB200). Tuned on B200
    up to 64 programs; above that the entries are the GB300 table's values.
    Logical-index fp8 batches take the qsa_fp8 kernel.
    """
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8 and base_programs <= 4:
        return 32, 64, 4
    if base_programs <= 24:
        return 64, 64, 2
    if base_programs <= 32:
        return (32, 32, 1) if is_fp8 else (32, 16, 1)
    if base_programs <= 64:
        return (32, 16, 1) if is_fp8 else (32, 8, 1)
    if base_programs <= 128:
        return 32, 4, 1
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 64, 1, 2


def _select_sm86_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int] | None:
    """(block_n, target_splits, num_warps) measured on sm_86, or None to keep the
    default table.

    The kernel is occupancy- and bandwidth-bound, not tensor-core bound. A
    16-column tile costs 16 KB of K/V (plus 4 KB of Q), so four CTAs fit in the
    100 KB of smem, against one CTA for the 64-column tile's 70 KB; four warps
    then keep ~16 warps/SM resident instead of 2. Measured on an RTX 3090 in the
    served TP2 geometry (8 query heads, 1 KV head, head_dim 256, bf16 cache,
    2051 selection columns): prefill is 1.21-1.34x faster at 1088/2048/4096-token
    chunks and 16K/64K/128K contexts. Split-K never pays for prefill (one split
    wins at every chunk size), while the verify range is merge-bound and prefers
    32 splits with the same tile. <= 4 rows keeps the default 64-way split (the
    merge dominates and the default wins), and 25+ rows plus the fp8 byte-decode
    path are unmeasured on sm_86, so both keep the default table.
    """
    if is_fp8:
        return None
    if use_prefill_config:
        if base_programs <= 512:
            return None
        return 16, 1, 4
    if 4 < base_programs <= 24:
        return 16, 32, 4
    return None


def _select_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    num_columns: int,
    is_fp8: bool = False,
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    Keyed on base_programs = num_rows * num_kv_heads. The bp > 2048 region splits
    on use_prefill_config (capture-stable: at FULL-graph capture max_query_len is
    the uniform decode/verify length). This default table was tuned on GB300;
    sm_120 (RTX PRO 6000 Blackwell) dispatches to _select_sm120_config instead,
    sm_90 (Hopper) to _select_sm90_config, sm_100 (B200/GB200) to
    _select_sm100_config, and sm_86 (RTX 3090) to _select_sm86_config when the
    QWEN4_QSA86 overlay is enabled.
    """
    base_programs = num_rows * num_kv_heads
    sm86 = (
        _select_sm86_config(base_programs, use_prefill_config, is_fp8)
        if _is_sm86()
        else None
    )
    if sm86 is not None:
        BLOCK_N, target_splits, num_warps = sm86
    elif _is_sm120():
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm90():
        BLOCK_N, target_splits, num_warps = _select_sm90_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm100():
        BLOCK_N, target_splits, num_warps = _select_sm100_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 1) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 1
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 128:
        BLOCK_N, target_splits, num_warps = 32, 4, 1
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 64, 4, 2
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    if is_fp8 and _is_sm80():
        # Wider tiles measured faster for the byte-decode path on A100;
        # unmeasured on sm_86, which keeps the table's tiles.
        BLOCK_N, num_warps = 128, 4
    num_tiles = triton.cdiv(num_columns, BLOCK_N)
    # Never more splits than tiles, never empty.
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


# --------------------------------------------------------------------------
# QWEN4_QSAMR: multi-row prefill kernel for sm_86 (opt-in, bf16 logical-index
# prefill only). One program attends ROWS adjacent query rows (M = ROWS *
# group_size MMA rows): a prep kernel builds, per row block, the sorted union of
# the rows' selected compressed blocks with a per-row selection bitmask (plus
# each row's open-group tail), and the attention kernel streams every union
# K/V tile once for all ROWS rows, masking each row to exactly its own
# selection. Same attention as _qsa_sparse_paged_gqa_splitk_kernel (scale,
# -1e20 masking, exp2 online softmax, bf16 P, bf16 output rounding, sigmoid
# gate); only the fp32 accumulation order differs. The union order is a pure
# function of the selected set (sorted block ids), so the output does not
# depend on the order top-k emits the ids. No atomics.
# --------------------------------------------------------------------------

# Union entries hold (slot << 16) | block_id: block ids must fit in 16 bits.
_QSAMR_MAX_BLOCK_IDS = 1 << 16


@lru_cache(maxsize=1)
def _is_qsamr() -> bool:
    """True on sm_86 with the multi-row prefill kernel enabled (QWEN4_QSAMR=1)."""
    return (
        os.environ.get("QWEN4_QSAMR", "0") == "1"
        and current_platform.get_device_capability() == (8, 6)
    )


class _QsamrParams(NamedTuple):
    min_rows: int  # prefill calls with fewer rows keep split-K
    block_rows: int  # query rows per program (M = block_rows * group size)
    block_n: int  # union columns (tokens) per tile
    num_warps: int
    num_stages: int
    num_dv: int  # head-dim chunks of the PV product / accumulator
    fallback_pct: int  # blocks with union pairs > pct% of selected pairs use split-K


def _parse_qsamr_params(raw: str) -> _QsamrParams:
    """Parse "min_rows,block_rows,block_n,num_warps,num_stages,num_dv,
    fallback_pct"; missing fields keep the defaults."""
    vals = list(_QSAMR_DEFAULTS)
    for i, part in enumerate(raw.split(",")[:7] if raw else []):
        vals[i] = int(part)
    return _QsamrParams(*vals)


@lru_cache(maxsize=1)
def _qsamr_params() -> _QsamrParams:
    """Launch parameters; QWEN4_QSAMR_CONFIG overrides them for tuning."""
    return _parse_qsamr_params(os.environ.get("QWEN4_QSAMR_CONFIG", ""))


# Measured on an RTX 3090 (notes/qsamr.md).
_QSAMR_DEFAULTS = _QsamrParams(
    min_rows=513,
    block_rows=8,
    block_n=64,
    num_warps=4,
    num_stages=1,
    num_dv=4,
    fallback_pct=300,
)


@triton.jit
def _qsamr_max_combine(a, b):
    return tl.maximum(a, b)


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsamr_union_kernel(
    indices_ptr,
    positions_ptr,
    token_to_req_ptr,
    block_table_ptr,
    meta_ptr,
    row_ptr,
    count_ptr,
    stride_indices_row,
    stride_table_req,
    num_rows,
    num_requests,
    num_cache_blocks,
    BLOCK_TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    UNION_STRIDE: tl.constexpr,
    LOG2_ROWS: tl.constexpr,
    FALLBACK_PCT: tl.constexpr,
) -> None:
    """Per row block: the sorted union of its rows' selected compressed blocks.

    Entry e of block b (e < count[b]):
      meta[b, e]  = row bits (0..15: row r of the block selected the block;
                    the open group's block id for tail entries)
                    | slot << 16 | tail << 20 | loadable tokens << 21
      row[b, e]   = physical cache row (page * PAGE_SIZE + offset) of its first token
    A row's request slot is the first row of the block with the same request.
    The sorted (slot, block) entries come first, then one tail entry per
    distinct (slot, open group) of the rows' open-group tails (tail bit set; the
    attention kernel masks each row to its own tail). Loadable tokens is 0 for
    entries the split-K kernel would mask (invalid request, page >= table
    width, physical page out of range), COMPRESS_RATIO for selected blocks and
    the longest tail in the block for tail entries.
    """
    block = tl.program_id(0)
    r = tl.arange(0, ROWS)
    rows = block * ROWS + r
    in_range = rows < num_rows
    request = tl.load(token_to_req_ptr + rows, mask=in_range, other=-1)
    position = tl.load(positions_ptr + rows, mask=in_range, other=-1)
    row_ok = in_range & (request >= 0) & (request < num_requests)
    seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
    visible = seq_len // COMPRESS_RATIO
    expanded = tl.minimum(visible, BLOCK_TOPK)
    same = request[:, None] == request[None, :]
    slot = tl.min(tl.where(same, r[None, :], ROWS), axis=1)
    MAX_BLOCK_ID: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE // COMPRESS_RATIO

    cols = tl.arange(0, TOPK_PAD)
    ids = tl.load(
        indices_ptr + rows[:, None].to(tl.int64) * stride_indices_row + cols[None, :],
        mask=row_ok[:, None] & (cols[None, :] < expanded[:, None]),
        other=-1,
    )
    # Ids >= MAX_BLOCK_ID map to pages >= PAGE_TABLE_WIDTH, which split-K
    # masks token by token: drop them.
    ok = (ids >= 0) & (ids < MAX_BLOCK_ID)
    packed = (((slot[:, None] << 16) | ids) << 4) | r[:, None]
    key = tl.where(ok, packed, 0x7FFFFFFF)
    N: tl.constexpr = ROWS * TOPK_PAD
    # When every row's ids are monotone (ascending, or descending as with
    # VLLM_QSA_TOPK_SORT=1) the rows only need log2(ROWS) bitonic merge levels;
    # anything else takes a full bitonic sort. Both give the same sorted keys.
    nxt_col = tl.minimum(cols + 1, TOPK_PAD - 1)
    key_desc = tl.where(ok, packed, -1)
    ascending = tl.min(
        (key <= tl.gather(key, tl.broadcast_to(nxt_col[None, :], key.shape), 1)).to(
            tl.int32
        ),
        axis=1,
    )
    descending = tl.min(
        (
            key_desc
            >= tl.gather(key_desc, tl.broadcast_to(nxt_col[None, :], key.shape), 1)
        ).to(tl.int32),
        axis=1,
    )
    monotone = tl.min(tl.maximum(ascending, descending), axis=0) == 1
    if monotone:
        runs = tl.where(ascending[:, None] == 1, key, tl.flip(key_desc, 1))
        for level in tl.static_range(LOG2_ROWS):
            # Reverse every second run so each pair forms a bitonic sequence.
            pair_row = tl.arange(0, ROWS >> level)
            runs = tl.where((pair_row % 2 == 1)[:, None], tl.flip(runs, 1), runs)
            runs = tl.bitonic_merge(
                tl.reshape(runs, [ROWS >> (level + 1), TOPK_PAD << (level + 1)]), 1
            )
        flat = tl.reshape(runs, [N])
    else:
        flat = tl.sort(tl.reshape(key, [N]))
    key = flat
    idx = tl.arange(0, N)
    prev = tl.gather(key, tl.maximum(idx - 1, 0), 0)
    nxt = tl.gather(key, tl.minimum(idx + 1, N - 1), 0)
    valid = (key >= 0) & (key != 0x7FFFFFFF)
    entry = key >> 4
    # A row listing the same block twice contributes its bit once.
    first_key = (idx == 0) | (key != prev)
    seg_first = (idx == 0) | (entry != (prev >> 4))
    seg_last = (idx == N - 1) | (entry != (nxt >> 4))
    bits = tl.where(valid & first_key, 1 << (key & 15), 0)
    # Segmented OR of distinct bits == segmented sum.
    incl = tl.cumsum(bits, 0)
    seg_base = tl.associative_scan(
        tl.where(seg_first, incl - bits, 0), 0, _qsamr_max_combine
    )
    keep = valid & seg_last
    row_bits = incl - seg_base
    base = block.to(tl.int64) * UNION_STRIDE

    # Open-group tails: one entry per distinct (slot, group) with a tail; its
    # extent is the longest tail of the rows sharing it.
    tail_len = seq_len - visible * COMPRESS_RATIO
    has_tail = row_ok & (tail_len > 0) & (visible < MAX_BLOCK_ID)
    tail_key = (slot << 16) | visible
    same_tail = (tail_key[:, None] == tail_key[None, :]) & has_tail[None, :]
    earlier = (same_tail & (r[None, :] < r[:, None])).to(tl.int32)
    tail_active = has_tail & (tl.max(earlier, axis=1) == 0)
    extent = tl.max(tl.where(same_tail, tail_len[None, :], 0), axis=1)
    tail_meta = visible | (slot << 16) | (1 << 20)
    keep_i = keep.to(tl.int32)
    count = tl.sum(keep_i, 0)
    total = count + tl.sum(tail_active.to(tl.int32), 0)

    out_pos = tl.cumsum(keep_i, 0) - 1
    tl.store(
        meta_ptr + base + out_pos,
        row_bits | ((entry >> 16) << 16) | (COMPRESS_RATIO << 21),
        mask=keep,
    )
    # The row slot holds the block id until the page pass resolves it.
    tl.store(row_ptr + base + out_pos, entry & 0xFFFF, mask=keep)
    tail_pos = count + tl.cumsum(tail_active.to(tl.int32), 0) - 1
    tl.store(meta_ptr + base + tail_pos, tail_meta | (extent << 21), mask=tail_active)
    tl.store(row_ptr + base + tail_pos, visible, mask=tail_active)
    # Fallback: when the block's union is so wide that ROWS x union columns
    # cost more than the rows' own selections through split-K, mark the block
    # (count -1) for the per-row split-K launch and write no entries.
    selection = tl.sum(
        tl.where(row_ok, tl.minimum(visible, BLOCK_TOPK) * COMPRESS_RATIO + tail_len, 0),
        0,
    )
    fallback = (FALLBACK_PCT > 0) & (
        total * (COMPRESS_RATIO * ROWS * 100) > selection * FALLBACK_PCT
    )
    tl.store(count_ptr + block, tl.where(fallback, -1, total))
    total = tl.where(fallback, 0, total)

    # Resolve physical cache rows over the written entries (coalesced; a CTA
    # barrier makes the stores above visible to every thread).
    tl.debug_barrier()
    CHUNK: tl.constexpr = 1024
    for chunk in range(0, tl.cdiv(total, CHUNK)):
        e = chunk * CHUNK + tl.arange(0, CHUNK)
        e_ok = e < total
        meta = tl.load(meta_ptr + base + e, mask=e_ok, other=0)
        group = tl.load(row_ptr + base + e, mask=e_ok, other=0)
        request_e = tl.load(
            token_to_req_ptr + block * ROWS + ((meta >> 16) & 15), mask=e_ok, other=0
        )
        phys = tl.load(
            block_table_ptr
            + request_e * stride_table_req
            + group * COMPRESS_RATIO // PAGE_SIZE,
            mask=e_ok,
            other=-1,
        )
        loadable = (phys >= 0) & (phys < num_cache_blocks)
        tl.store(
            meta_ptr + base + e,
            tl.where(loadable, meta, meta & -14680065),  # clear bits 21..23
            mask=e_ok,
        )
        tl.store(
            row_ptr + base + e,
            tl.maximum(phys, 0) * PAGE_SIZE + (group * COMPRESS_RATIO) % PAGE_SIZE,
            mask=e_ok,
        )


@triton.jit
def _qsamr_load_v(v_ptrs, valid, d0, DV: tl.constexpr):
    dims = d0 + tl.arange(0, DV)
    return tl.load(v_ptrs + dims[None, :], mask=valid[:, None], other=0.0)


@triton.jit
def _qsamr_store_chunk(
    acc,
    inv_normalizer,
    has_values,
    out_ptrs,
    gate_ptrs,
    in_m,
    d0,
    DV: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    dims = d0 + tl.arange(0, DV)
    o = tl.where(has_values[:, None], acc * inv_normalizer[:, None], 0.0)
    # Same BF16 attention-output rounding before the FP32 gate as split-K.
    o = o.to(OUT_DTYPE).to(tl.float32)
    gate = tl.load(gate_ptrs + dims[None, :], mask=in_m[:, None], other=0.0)
    o = o * tl.sigmoid(gate.to(tl.float32))
    tl.store(out_ptrs + dims[None, :], o, mask=in_m[:, None])


@triton.jit(
    do_not_specialize=["num_rows", "num_requests"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsamr_attention_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    positions_ptr,
    token_to_req_ptr,
    meta_ptr,
    row_ptr,
    count_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_requests,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    UNION_STRIDE: tl.constexpr,
    NUM_DV: tl.constexpr,
) -> None:
    """ROWS query rows x GROUP_SIZE heads (M = ROWS * GROUP_SIZE) over the
    block's union entries. The PV product and accumulator are split into
    NUM_DV head-dim chunks (1, 2 or 4) so that each dot has N <= M: Triton
    then lays the warps out along M (one 16-row MMA slab per warp, row
    reductions inside a warp) instead of along N.
"""
    block = tl.program_id(0)
    kv_head = tl.program_id(1)
    count = tl.load(count_ptr + block)
    if count < 0:
        return  # fallback block: _qsamr_fallback_kernel attends its rows
    base = block.to(tl.int64) * UNION_STRIDE
    BLOCK_M: tl.constexpr = ROWS * GROUP_SIZE
    ENTRIES: tl.constexpr = BLOCK_N // COMPRESS_RATIO
    DV: tl.constexpr = HEAD_DIM // NUM_DV

    m = tl.arange(0, BLOCK_M)
    r_m = m // GROUP_SIZE
    h_m = m % GROUP_SIZE
    row_m = block * ROWS + r_m
    in_m = row_m < num_rows
    request_m = tl.load(token_to_req_ptr + row_m, mask=in_m, other=-1)
    position_m = tl.load(positions_ptr + row_m, mask=in_m, other=-1)
    row_ok_m = in_m & (request_m >= 0) & (request_m < num_requests)
    seq_len_m = tl.maximum(position_m.to(tl.int32) + 1, 0)
    group_m = seq_len_m // COMPRESS_RATIO
    tail_len_m = seq_len_m - group_m * COMPRESS_RATIO
    # Same slot rule as the prep kernel; rows that attend nothing (invalid
    # request, out of range) get a slot no entry has.
    r = tl.arange(0, ROWS)
    request_r = tl.load(
        token_to_req_ptr + block * ROWS + r, mask=block * ROWS + r < num_rows, other=-1
    )
    slot_m = tl.min(
        tl.where(request_m[:, None] == request_r[None, :], r[None, :], ROWS), axis=1
    )
    slot_m = tl.where(row_ok_m, slot_m, 31)

    dim_offsets = tl.arange(0, HEAD_DIM)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row_m[:, None].to(tl.int64) * stride_q_row
        + (first_head + h_m[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=in_m[:, None],
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, DV), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, DV), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, DV), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, DV), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    column_offsets = tl.arange(0, BLOCK_N)
    entry_offsets = column_offsets // COMPRESS_RATIO
    within = column_offsets % COMPRESS_RATIO
    for tile in range(0, tl.cdiv(count, ENTRIES)):
        e = tile * ENTRIES + entry_offsets
        e_ok = e < count
        meta = tl.load(meta_ptr + base + e, mask=e_ok, other=0)
        cache_row = tl.load(row_ptr + base + e, mask=e_ok, other=0) + within
        valid = within < ((meta >> 21) & 7)
        cache_page = (cache_row // PAGE_SIZE).to(tl.int64)
        page_offset = cache_row % PAGE_SIZE
        keys = tl.load(
            k_cache_ptr
            + cache_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        v_ptrs = (
            v_cache_ptr
            + cache_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
        )
        v0 = _qsamr_load_v(v_ptrs, valid, 0, DV)
        if NUM_DV >= 2:
            v1 = _qsamr_load_v(v_ptrs, valid, DV, DV)
        if NUM_DV == 4:
            v2 = _qsamr_load_v(v_ptrs, valid, 2 * DV, DV)
            v3 = _qsamr_load_v(v_ptrs, valid, 3 * DV, DV)
        # Row m attends column n iff n's entry is in m's request slot and m
        # selected n's block, or it is m's own open-group tail entry and n is
        # within m's tail.
        slot_n = (meta >> 16) & 15
        is_tail = ((meta >> 20) & 1) != 0
        selected = (((meta[None, :] >> r_m[:, None]) & 1) != 0) & ~is_tail[None, :]
        in_tail = (
            is_tail[None, :]
            & ((meta[None, :] & 0xFFFF) == group_m[:, None])
            & (within[None, :] < tail_len_m[:, None])
        )
        attend = (
            (selected | in_tail)
            & (slot_m[:, None] == slot_n[None, :])
            & valid[None, :]
        )
        scores = tl.dot(query, keys)
        scores *= score_scale
        scores = tl.where(attend, scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(attend, tl.math.exp2(scores - next_max[:, None]), 0.0)
        p = probabilities.to(v0.dtype)
        acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
        if NUM_DV >= 2:
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
        if NUM_DV == 4:
            acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
            acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    out_ptrs = (
        output_ptr
        + row_m[:, None].to(tl.int64) * stride_output_row
        + (first_head + h_m[:, None]) * stride_output_head
    )
    gate_ptrs = (
        output_gate_ptr
        + row_m[:, None].to(tl.int64) * stride_output_gate_row
        + (first_head + h_m[:, None]) * stride_output_gate_head
    )
    OUT_DTYPE: tl.constexpr = output_ptr.dtype.element_ty
    _qsamr_store_chunk(
        acc0, inv_normalizer, has_values, out_ptrs, gate_ptrs, in_m, 0, DV, OUT_DTYPE
    )
    if NUM_DV >= 2:
        _qsamr_store_chunk(
            acc1, inv_normalizer, has_values, out_ptrs, gate_ptrs, in_m, DV, DV,
            OUT_DTYPE,
        )
    if NUM_DV == 4:
        _qsamr_store_chunk(
            acc2, inv_normalizer, has_values, out_ptrs, gate_ptrs, in_m, 2 * DV, DV,
            OUT_DTYPE,
        )
        _qsamr_store_chunk(
            acc3, inv_normalizer, has_values, out_ptrs, gate_ptrs, in_m, 3 * DV, DV,
            OUT_DTYPE,
        )


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsamr_fallback_kernel(
    count_ptr,
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """The split-K kernel (one split) for the rows of fallback blocks only."""
    if tl.load(count_ptr + tl.program_id(0) // ROWS) >= 0:
        return
    _qsa_sparse_paged_gqa_splitk_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        indices_ptr,
        positions_or_counts_ptr,
        block_table_ptr,
        token_to_req_ptr,
        output_ptr,
        output_ptr,
        output_ptr,
        softmax_scale,
        output_scale,
        output_gate_ptr,
        stride_q_row,
        stride_q_head,
        stride_k_block,
        stride_k_token,
        stride_k_head,
        stride_v_block,
        stride_v_token,
        stride_v_head,
        stride_indices_row,
        1,
        stride_table_req,
        stride_output_row,
        stride_output_head,
        stride_output_gate_row,
        stride_output_gate_head,
        num_rows,
        num_cache_blocks,
        num_requests,
        TOPK,
        BLOCK_TOPK,
        COMPRESS_RATIO,
        PAGE_SIZE,
        PAGE_TABLE_WIDTH,
        GROUP_SIZE,
        HEAD_DIM,
        NUM_QUERY_HEADS,
        1,
        NUM_TILES,
        BLOCK_M,
        BLOCK_N,
        0,
    )


def _qsamr_union_width(block_rows: int, block_topk: int) -> int:
    return block_rows * triton.next_power_of_2(block_topk) + block_rows


def _use_qsamr(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    use_prefill_config: bool,
    is_fp8: bool,
    valid_counts: torch.Tensor | None,
    compress_ratio: int,
) -> bool:
    """Multi-row prefill dispatch: QWEN4_QSAMR=1 on sm_86, bf16 logical-index
    prefill with at least min_rows rows; everything else keeps split-K."""
    if not use_prefill_config or is_fp8 or valid_counts is not None:
        return False
    if not _is_qsamr():
        return False
    p = _qsamr_params()
    group_size = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    return (
        q.shape[0] >= p.min_rows
        and group_size & (group_size - 1) == 0
        and 2 <= p.block_rows <= 16
        and p.block_rows & (p.block_rows - 1) == 0
        and p.block_rows * group_size >= 16
        and compress_ratio in (1, 2, 4)  # entry token count is a 3-bit field
        and page_size % compress_ratio == 0
        and block_table.shape[1] * page_size // compress_ratio
        <= _QSAMR_MAX_BLOCK_IDS
        and p.block_n % compress_ratio == 0
        and p.num_dv in (1, 2, 4)
        and q.shape[2] % (16 * p.num_dv) == 0
    )


def _qsamr_prepare(
    indices: torch.Tensor,
    positions: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    k_cache: torch.Tensor,
    compress_ratio: int,
    block_rows: int,
    fallback_pct: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Union prep: ([2, blocks, width] meta/row entries, [blocks] counts; -1
    marks a fallback block)."""
    num_rows = indices.shape[0]
    block_topk = indices.shape[1]
    num_blocks = triton.cdiv(num_rows, block_rows)
    union_width = _qsamr_union_width(block_rows, block_topk)
    meta = torch.empty(
        (2, num_blocks, union_width), dtype=torch.int32, device=indices.device
    )
    counts = torch.empty((num_blocks,), dtype=torch.int32, device=indices.device)
    _qsamr_union_kernel[(num_blocks,)](
        indices,
        positions,
        token_to_req,
        block_table,
        meta[0],
        meta[1],
        counts,
        indices.stride(0),
        block_table.stride(0),
        num_rows,
        block_table.shape[0],
        k_cache.shape[0],
        BLOCK_TOPK=block_topk,
        TOPK_PAD=triton.next_power_of_2(block_topk),
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        ROWS=block_rows,
        UNION_STRIDE=union_width,
        LOG2_ROWS=block_rows.bit_length() - 1,
        FALLBACK_PCT=fallback_pct,
        num_warps=16 if block_rows >= 16 else 8,
        num_stages=1,
    )
    return meta, counts


def _qsa_sparse_paged_multirow(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    positions: torch.Tensor,
    compress_ratio: int,
    params: "_QsamrParams | None" = None,
) -> torch.Tensor:
    """Prep (union) + multi-row attention; see the block comment above."""
    p = params if params is not None else _qsamr_params()
    num_rows = q.shape[0]
    num_blocks = triton.cdiv(num_rows, p.block_rows)
    union_width = _qsamr_union_width(p.block_rows, indices.shape[1])
    meta, counts = _qsamr_prepare(
        indices,
        positions,
        token_to_req,
        block_table,
        k_cache,
        compress_ratio,
        p.block_rows,
        p.fallback_pct,
    )
    _qsamr_attention_kernel[(num_blocks, k_cache.shape[2])](
        q,
        k_cache,
        v_cache,
        positions,
        token_to_req,
        meta[0],
        meta[1],
        counts,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        block_table.shape[0],
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        GROUP_SIZE=q.shape[1] // k_cache.shape[2],
        HEAD_DIM=q.shape[2],
        ROWS=p.block_rows,
        BLOCK_N=p.block_n,
        UNION_STRIDE=union_width,
        NUM_DV=p.num_dv,
        num_warps=p.num_warps,
        num_stages=p.num_stages,
    )
    if p.fallback_pct:
        block_n = 16  # the qsa86 prefill config: (16, 1 split, 4 warps)
        width = qsa_selection_width(indices.shape[1], compress_ratio)
        _qsamr_fallback_kernel[(num_rows, k_cache.shape[2])](
            counts,
            q,
            k_cache,
            v_cache,
            indices,
            positions,
            block_table,
            token_to_req,
            out,
            softmax_scale,
            output_scale,
            output_gate_view,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            indices.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            output_gate_view.stride(0),
            output_gate_view.stride(1),
            num_rows,
            k_cache.shape[0],
            block_table.shape[0],
            ROWS=p.block_rows,
            TOPK=width,
            BLOCK_TOPK=indices.shape[1],
            COMPRESS_RATIO=compress_ratio,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=q.shape[1] // k_cache.shape[2],
            HEAD_DIM=q.shape[2],
            NUM_QUERY_HEADS=q.shape[1],
            NUM_TILES=triton.cdiv(width, block_n),
            BLOCK_M=triton.next_power_of_2(q.shape[1] // k_cache.shape[2]),
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
    positions: torch.Tensor | None = None,
    compress_ratio: int = 0,
    valid_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 or FP8-e4m3 K/V caches.

    An fp8 cache is a native e4m3 view on sm_89+ and the raw uint8 storage
    below sm_89 (no Triton fp8e4nv pointer type there); the kernel dequantizes
    either on load. k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    By default (`valid_counts is None`), `indices` holds `[rows, block_topk]`
    compressed block IDs (-1 padded, valid entries first) and `positions`
    holds each row's query position; the kernels attend those blocks' tokens
    plus the open group's causal tail (see qsa_indexer.qsa_selected_tokens).
    Blackwell FP8 logical-index batches use the kernel in qsa_fp8. With
    `valid_counts` (e.g. HiSparse), `indices` instead holds
    `[rows, selection_width]` resolved physical rows of the supplied cache
    view, which split-K reads without the block table.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if indices.ndim != 2 or indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if valid_counts is None:
        if indices.shape[1] < 1:
            raise ValueError("QSA block IDs must have at least one column")
        if (
            positions is None
            or positions.shape != (q.shape[0],)
            or positions.dtype != torch.int64
        ):
            raise ValueError("QSA positions must be one int64 entry per query")
        if compress_ratio <= 0:
            raise ValueError("QSA block-ID attention requires compress_ratio > 0")
        assert q.device == positions.device and positions.stride(0) == 1
    elif valid_counts.shape != (q.shape[0],) or valid_counts.dtype != torch.int32:
        raise ValueError("QSA valid counts must be one int32 count per query")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert k_cache.dtype == v_cache.dtype
    is_fp8 = k_cache.dtype != torch.bfloat16
    if is_fp8:
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
        if k_cache.dtype == torch.uint8:
            # Below sm_89 Triton lacks fp8e4nv pointers, so Q goes as raw bytes
            # too. _maybe_dequant yields x * 2^-8 for Q, K and V: fold 2^16
            # into the scores and 2^8 into the output.
            assert q.dtype == torch.float8_e4m3fn
            q = q.view(torch.uint8)
            softmax_scale *= 256.0 * 256.0
            output_scale *= 256.0
        else:
            assert k_cache.dtype == torch.float8_e4m3fn
            assert q.dtype == torch.float8_e4m3fn
    else:
        assert q.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == torch.bfloat16 and out.device == q.device
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    if valid_counts is None and qsa_fp8.use_fp8_decode_kernel(
        q.shape[0] * k_cache.shape[2], k_cache.dtype
    ):
        assert positions is not None
        return qsa_fp8.qsa_sparse_paged_decode(
            q,
            k_cache,
            v_cache,
            indices,
            positions,
            block_table,
            token_to_req,
            out,
            output_gate_view,
            softmax_scale,
            output_scale,
            compress_ratio,
        )
    if _use_qsamr(
        q,
        k_cache,
        block_table,
        use_prefill_config,
        is_fp8,
        valid_counts,
        compress_ratio,
    ):
        assert positions is not None
        return _qsa_sparse_paged_multirow(
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            out,
            output_gate_view,
            softmax_scale,
            output_scale,
            positions,
            compress_ratio,
        )
    return _qsa_sparse_paged_splitk(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        output_gate_view,
        softmax_scale,
        output_scale,
        positions=positions,
        compress_ratio=compress_ratio,
        valid_counts=valid_counts,
    )


def _qsa_sparse_paged_splitk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    *,
    positions: torch.Tensor | None,
    compress_ratio: int,
    valid_counts: torch.Tensor | None,
) -> torch.Tensor:
    """The split-K kernel (and merge) at _select_config's config."""
    is_fp8 = k_cache.dtype != torch.bfloat16
    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    physical_indices = valid_counts is not None
    if valid_counts is None:
        assert positions is not None
        positions_or_counts = positions
        block_topk = indices.shape[1]
        selection_width = qsa_selection_width(block_topk, compress_ratio)
    else:
        positions_or_counts = valid_counts
        block_topk = 0
        selection_width = indices.shape[1]
    block_n, partial_warps, num_tiles, num_splits = _select_config(
        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8
    )

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        indices,
        positions_or_counts,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        indices.stride(0),
        positions_or_counts.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)
        if physical_indices
        else 0,
        num_warps=partial_warps,
        num_stages=2,
        launch_pdl=use_pdl,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=use_pdl,
    )
    return out


def warmup_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    block_topk: int,
    compress_ratio: int,
    physical_indices: bool = False,
) -> tuple[tuple[int | str, ...], ...]:
    """Warm split-K/merge and, for logical indices, the Blackwell FP8 kernel."""
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    head_dim = kv_cache.shape[-1] // 2
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    # An fp8 cache is allocated as uint8 storage; warm the dtype the impl hands
    # over: an e4m3 view on sm_89+, the raw bytes below.
    is_fp8 = kv_cache.dtype == torch.uint8
    fp8_dtype = (
        torch.float8_e4m3fn
        if current_platform.has_device_capability(89)
        else torch.uint8
    )
    cache_dtype = fp8_dtype if is_fp8 else key_cache.dtype
    # physical_indices=True (HiSparse) bypasses block_table and stays on split-K.
    if not physical_indices and qsa_fp8.use_fp8_decode_kernel(1, cache_dtype):
        return qsa_fp8.warmup_qsa_fp8_decode(
            kv_cache,
            block_table,
            num_query_heads=num_query_heads,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
        )
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)

    # Every config the dispatch can pick for this group size.
    profiles = {
        _select_config(
            num_rows, num_kv_heads, use_prefill_config, selection_width, is_fp8
        )
        for num_rows in range(1, 8193)
        for use_prefill_config in (False, True)
    }

    # Preserve stride specialization. Batch and cache-pool sizes are runtime
    # bounds, so do_not_specialize lets warmup cover their different values.
    num_rows = 16
    num_requests = 16
    q_ptr = TritonWarmupTensor(
        cache_dtype if is_fp8 else torch.bfloat16,
        shape=(num_rows, num_query_heads, head_dim),
    )
    k_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
    )
    v_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
    )
    if physical_indices:
        indices_width = selection_width
        indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, indices_width))
        counts_or_positions_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows,))
    else:
        indices_width = block_topk
        indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, block_topk))
        counts_or_positions_ptr = TritonWarmupTensor(torch.int64, shape=(num_rows,))
    counts_stride = 1
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = kv_cache.shape[0]

    warmed: list[tuple[int | str, ...]] = []
    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        if num_splits == 1:
            partial_output_ptr = output_ptr
            partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_splits, num_rows, num_query_heads, head_dim),
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        _qsa_sparse_paged_gqa_splitk_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            indices_ptr,
            counts_or_positions_ptr,
            block_table_ptr,
            token_to_req_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            1.0,
            1.0,
            output_gate_ptr,
            row_stride,
            head_stride,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            indices_width,
            counts_stride,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            BLOCK_TOPK=0 if physical_indices else block_topk,
            COMPRESS_RATIO=0 if physical_indices else compress_ratio,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            PHYSICAL_BLOCK_STRIDE=key_cache.stride(0) // key_cache.stride(1)
            if physical_indices
            else 0,
            num_warps=warps,
            num_stages=2,
            launch_pdl=use_pdl,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
                launch_pdl=use_pdl,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, warps))
    if not physical_indices and not is_fp8:
        warmed.extend(
            _warmup_qsamr(
                key_cache,
                value_cache,
                block_table,
                num_query_heads=num_query_heads,
                block_topk=block_topk,
                compress_ratio=compress_ratio,
            )
        )
    return tuple(warmed)


def _warmup_qsamr(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    block_topk: int,
    compress_ratio: int,
) -> list[tuple[int | str, ...]]:
    """Compile the multi-row prefill kernels when QWEN4_QSAMR=1 would use them."""
    head_dim = key_cache.shape[-1]
    num_rows = 4096
    meta_q = torch.empty(
        (num_rows, num_query_heads, head_dim), dtype=torch.bfloat16, device="meta"
    )
    if not _use_qsamr(
        meta_q, key_cache, block_table, True, False, None, compress_ratio
    ):
        return []
    p = _qsamr_params()
    num_kv_heads = key_cache.shape[2]
    num_blocks = triton.cdiv(num_rows, p.block_rows)
    union_width = _qsamr_union_width(p.block_rows, block_topk)
    i32 = torch.int32
    meta_ptr = TritonWarmupTensor(i32, shape=(num_blocks, union_width))
    row_ptr = TritonWarmupTensor(i32, shape=(num_blocks, union_width))
    count_ptr = TritonWarmupTensor(i32, shape=(num_blocks,))
    positions_ptr = TritonWarmupTensor(torch.int64, shape=(num_rows,))
    token_to_req_ptr = TritonWarmupTensor(i32, shape=(num_rows,))
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    _qsamr_union_kernel.warmup(
        TritonWarmupTensor(i32, shape=(num_rows, block_topk)),
        positions_ptr,
        token_to_req_ptr,
        block_table_ptr,
        meta_ptr,
        row_ptr,
        count_ptr,
        block_topk,
        block_table.stride(0),
        num_rows,
        16,
        key_cache.shape[0],
        BLOCK_TOPK=block_topk,
        TOPK_PAD=triton.next_power_of_2(block_topk),
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=key_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        ROWS=p.block_rows,
        UNION_STRIDE=union_width,
        LOG2_ROWS=p.block_rows.bit_length() - 1,
        FALLBACK_PCT=p.fallback_pct,
        num_warps=16 if p.block_rows >= 16 else 8,
        num_stages=1,
        grid=(num_blocks,),
    )
    row_stride = num_query_heads * head_dim
    rows_view = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    _qsamr_attention_kernel.warmup(
        rows_view,
        TritonWarmupTensor(
            key_cache.dtype,
            shape=tuple(key_cache.shape),
            strides=tuple(key_cache.stride()),
        ),
        TritonWarmupTensor(
            value_cache.dtype,
            shape=tuple(value_cache.shape),
            strides=tuple(value_cache.stride()),
        ),
        positions_ptr,
        token_to_req_ptr,
        meta_ptr,
        row_ptr,
        count_ptr,
        rows_view,
        1.0,
        1.0,
        rows_view,
        row_stride,
        head_dim,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        row_stride,
        head_dim,
        row_stride,
        head_dim,
        num_rows,
        16,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=key_cache.shape[1],
        GROUP_SIZE=num_query_heads // num_kv_heads,
        HEAD_DIM=head_dim,
        ROWS=p.block_rows,
        BLOCK_N=p.block_n,
        UNION_STRIDE=union_width,
        NUM_DV=p.num_dv,
        num_warps=p.num_warps,
        num_stages=p.num_stages,
        grid=(num_blocks, num_kv_heads),
    )
    if p.fallback_pct:
        width = qsa_selection_width(block_topk, compress_ratio)
        _qsamr_fallback_kernel.warmup(
            count_ptr,
            rows_view,
            TritonWarmupTensor(
                key_cache.dtype,
                shape=tuple(key_cache.shape),
                strides=tuple(key_cache.stride()),
            ),
            TritonWarmupTensor(
                value_cache.dtype,
                shape=tuple(value_cache.shape),
                strides=tuple(value_cache.stride()),
            ),
            TritonWarmupTensor(i32, shape=(num_rows, block_topk)),
            positions_ptr,
            block_table_ptr,
            token_to_req_ptr,
            rows_view,
            1.0,
            1.0,
            rows_view,
            row_stride,
            head_dim,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            block_topk,
            block_table.stride(0),
            row_stride,
            head_dim,
            row_stride,
            head_dim,
            num_rows,
            key_cache.shape[0],
            16,
            ROWS=p.block_rows,
            TOPK=width,
            BLOCK_TOPK=block_topk,
            COMPRESS_RATIO=compress_ratio,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=num_query_heads // num_kv_heads,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_TILES=triton.cdiv(width, 16),
            BLOCK_M=triton.next_power_of_2(num_query_heads // num_kv_heads),
            BLOCK_N=16,
            num_warps=4,
            num_stages=2,
            grid=(num_rows, num_kv_heads),
        )
    return [("qsamr", p.block_rows, p.block_n, p.num_warps, p.fallback_pct)]


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "qsa_compress_groups_with_ratio",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "warmup_qsa_sparse_paged_attention",
]
