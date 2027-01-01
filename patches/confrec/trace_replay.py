# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import torch

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor
from vllm.v1.worker.gpu.states import RequestState


CUR = None  # [confrec] the live TraceReplayState


class TraceReplayState:
    """Per-request state for inference trace-replay.

    When a request carries `SamplingParams.trace_decode_token_ids`, the
    sampler overwrites the sampled token at each decode step with the
    predetermined trace token, while real logprobs and ranks are still computed
    from the unmodified logit distribution. The replay step for a request is
    derived entirely from GPU state (`total_len - prompt_len`), so no CPU
    synchronization or async placeholder handling is needed.
    """

    def __init__(self, req_states: RequestState):
        # [specfield] measurement only: accept one token per step and log the drafts
        # proposed at every output position (the drafter's acceptance everywhere, not only at step starts)
        self._field_path = os.environ.get("QWEN4_FIELD", "")
        self._field_cur: list[torch.Tensor] = []
        self._field_on = False
        self._field_done: list[list[int]] = []
        self.max_num_reqs = req_states.max_num_reqs
        self.device = req_states.device
        self.req_states = req_states
        self.trace_token_ids = StagedWriteTensor(
            (self.max_num_reqs, req_states.max_model_len),
            dtype=torch.int32,
            device=self.device,
            uva_instead_of_gpu=True,
        )
        self.trace_len = UvaBackedTensor(self.max_num_reqs, dtype=torch.int32)
        global CUR
        CUR = self
        self.rec_dir = os.environ.get("QWEN4_CONFREC", "")
        self.rec_one = os.environ.get("QWEN4_CONFREC_ONE", "1") == "1"  # accept one token per step: records every position
        self.slot_serial: dict[int, int] = {}
        self.serials: list[list[int]] = []  # serial -> [len(trace), prompt_len, *trace[:64]]

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        trace = sampling_params.trace_decode_token_ids
        if trace is None:  # [specfield] the Rust frontend has no trace field; vllm_xargs={"trace": [...]} reaches us here
            trace = (sampling_params.extra_args or {}).get("trace")
        self.slot_serial[req_idx] = -1
        if trace is not None and self.rec_dir:
            self.slot_serial[req_idx] = len(self.serials)
            self.serials.append([len(trace), int(self.req_states.prompt_len.np[req_idx]), *trace[:64]])
        self._field_flush()
        self._field_on = trace is not None  # warm-up batches and plain requests are not logged
        if trace is not None:
            self.trace_len.np[req_idx] = len(trace)
            self.trace_token_ids.stage_write(req_idx, 0, trace)
        else:
            self.trace_len.np[req_idx] = 0

    def _field_flush(self) -> None:
        if not self._field_path or not self._field_cur:
            return
        self._field_done.append([t.tolist() for t in torch.stack(self._field_cur).cpu()])
        self._field_cur = []
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() == 0:
            import json

            with open(self._field_path, "w") as fh:
                json.dump(self._field_done, fh)

    def apply_staged_writes(self) -> None:
        self.trace_len.copy_to_uva()
        self.trace_token_ids.apply_write()

    def apply_trace(
        self,
        sampled: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        apply_trace_tokens(
            sampled,
            idx_mapping,
            self.trace_token_ids.gpu,
            self.trace_len.gpu,
            self.req_states.total_len.gpu,
            self.req_states.prompt_len.gpu,
        )

    def apply_trace_to_verified(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        draft_sampled: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        apply_trace_tokens_to_verified(
            sampled,
            num_sampled,
            draft_sampled,
            cu_num_logits,
            idx_mapping,
            self.trace_token_ids.gpu,
            self.trace_len.gpu,
            self.req_states.total_len.gpu,
            self.req_states.prompt_len.gpu,
        )
        if self.rec_dir and self.rec_one:
            num_sampled.clamp_(max=1)
        if self._field_path and self._field_on:
            step = self.req_states.total_len.gpu[idx_mapping] - self.req_states.prompt_len.gpu[idx_mapping]
            self._field_cur.append(torch.cat([step[:1].to(torch.int64), draft_sampled[1:].to(torch.int64)]))
            num_sampled.fill_(1)


@triton.jit
def _trace_replay_kernel(
    sampled_ptr,  # [num_reqs], int64, mutated in place
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx
    trace_token_ids_ptr,  # [max_num_reqs, max_model_len], int32
    trace_token_ids_stride,
    trace_len_ptr,  # [max_num_reqs], int32
    total_len_ptr,  # [max_num_reqs], int32
    prompt_len_ptr,  # [max_num_reqs], int32
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_state_idx < 0:
        return

    trace_len = tl.load(trace_len_ptr + req_state_idx)
    if trace_len <= 0:
        return

    # The token being sampled now is output token number
    # (total_len - prompt_len): total_len reflects tokens committed through the
    # previous step (post_update runs after sampling).
    step = tl.load(total_len_ptr + req_state_idx) - tl.load(
        prompt_len_ptr + req_state_idx
    )
    if step < 0 or step >= trace_len:
        return

    token_id = tl.load(
        trace_token_ids_ptr + req_state_idx * trace_token_ids_stride + step
    )
    tl.store(sampled_ptr + batch_idx, token_id.to(tl.int64))


def apply_trace_tokens(
    sampled: torch.Tensor,
    idx_mapping: torch.Tensor,
    trace_token_ids: torch.Tensor,
    trace_len: torch.Tensor,
    total_len: torch.Tensor,
    prompt_len: torch.Tensor,
) -> None:
    """Overwrite `sampled` in place with trace tokens for the current step."""
    num_reqs = idx_mapping.shape[0]
    _trace_replay_kernel[(num_reqs,)](
        sampled,
        idx_mapping,
        trace_token_ids,
        trace_token_ids.stride(0),
        trace_len,
        total_len,
        prompt_len,
    )


@triton.jit
def _trace_replay_verified_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    trace_token_ids_ptr,
    trace_token_ids_stride,
    trace_len_ptr,
    total_len_ptr,
    prompt_len_ptr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    if req_state_idx < 0:
        return

    trace_len = tl.load(trace_len_ptr + req_state_idx)
    if trace_len <= 0:
        return

    step = tl.load(total_len_ptr + req_state_idx) - tl.load(
        prompt_len_ptr + req_state_idx
    )
    if step < 0 or step >= trace_len:
        return

    start = tl.load(cu_num_logits_ptr + req_idx)
    num_draft_tokens = tl.load(cu_num_logits_ptr + req_idx + 1) - start - 1
    num_replayed = tl.minimum(num_draft_tokens + 1, trace_len - step)
    trace_row = (
        trace_token_ids_ptr + req_state_idx.to(tl.int64) * trace_token_ids_stride + step
    )
    num_accepted = tl.zeros((), tl.int32)
    matching = tl.full((), 1, tl.int1)
    for i in range(num_replayed):
        if matching:
            token_id = tl.load(trace_row + i).to(tl.int64)
            tl.store(sampled_ptr + req_idx * sampled_stride + i, token_id)
            num_accepted = i + 1
            draft_token_id = tl.load(
                draft_sampled_ptr + start + i + 1,
                mask=i < num_draft_tokens,
                other=-1,
            ).to(tl.int64)
            matching = draft_token_id == token_id
    tl.store(num_sampled_ptr + req_idx, num_accepted)


def apply_trace_tokens_to_verified(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    trace_token_ids: torch.Tensor,
    trace_len: torch.Tensor,
    total_len: torch.Tensor,
    prompt_len: torch.Tensor,
) -> None:
    """Replace verified tokens with the trace, accepting each draft only if it
    equals the trace token at its position."""
    num_reqs = idx_mapping.shape[0]
    _trace_replay_verified_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        trace_token_ids,
        trace_token_ids.stride(0),
        trace_len,
        total_len,
        prompt_len,
    )
