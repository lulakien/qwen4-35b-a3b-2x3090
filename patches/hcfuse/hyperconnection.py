# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu
from .ops.hc import (
    SM100_DOWN_MIN_M,
    BlockOutput,
    GatedSharedMoEOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_tcgen05_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)

# sm86 patch (opt-in, QWEN4_HCFUSE=1): fused HC mix for 1 <= M <= 16 tokens with w8dense int8 weights
# (down+inject GEMV -> silu -> up GEMV -> sigmoid-gated mean in one Triton launch, /hcfuse/hcfuse.py). The
# (combine+)RMSNorm before it is unchanged; anything unsupported takes the stock path.
_HCFUSE = None
if (
    __import__("os").environ.get("QWEN4_HCFUSE", "0") == "1"
    and current_platform.get_device_capability() == (8, 6)
):
    import sys as _sys

    _sys.path.insert(0, __import__("os").environ.get("QWEN4_HCFUSE_DIR", "/hcfuse"))
    import hcfuse as _HCFUSE  # noqa: E402


# sm86 patch (opt-in, QWEN4_HC_PREFETCH=1 with the hostll overlay's HOSTAR_PF_BLOCKS > 0): every fused mix learns
# which fused mix ran right after it (its successor) and, once known, arms an L2 prefetch of the successor's int8
# weights; the next host all-reduce (the one between this block and the successor's mix) issues it from extra CTAs
# while it waits on PCIe. A hint only: a stale or wrong successor costs bandwidth, never correctness. In decode the
# order is fixed, so CUDA-graph capture bakes the right addresses.
_HC_PREFETCH = __import__("os").environ.get("QWEN4_HC_PREFETCH", "0") == "1"
_HC_PF_LAST: list = [None]
# [l2pf] QWEN4_L2PF gate:MB: the fused mix before a MoE block preloads the router gate's weight into L2 (l2pf.py);
# QWEN4_L2PF_MIX_MODE = hcfuse's PF (1 up tail, 2 down tail, 3 extra CTAs)
if _HCFUSE is not None:
    import l2pf as _PF  # noqa: E402

    _PF_MIX = "gate" in _PF.SPEC
    _PF_MIX_MODE = int(__import__("os").environ.get("QWEN4_L2PF_MIX_MODE", "1"))
else:
    _PF, _PF_MIX, _PF_MIX_MODE = None, 0, 1


def _hc_prefetch_next(mod, wd: torch.Tensor, wu: torch.Tensor) -> None:
    if not _HC_PREFETCH:
        return
    prev = _HC_PF_LAST[0]
    if prev is not None and prev is not mod:
        prev.__dict__["_hc_pf_next"] = (wd, wu)
    _HC_PF_LAST[0] = mod
    nxt = mod.__dict__.get("_hc_pf_next")
    har = __import__("sys").modules.get("hostar")
    if nxt is not None and har is not None and hasattr(har, "set_prefetch"):
        har.set_prefetch(*nxt)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use `use_combine=False` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject).
    Eligible down+inject projections use the fused SiLU GEMM; other projections
    use their Linear module's GEMM dispatch.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
            weight = self.input_mix_weight_down_block_inject.weight
            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
            self._use_hc_down_silu_sm100 = (
                not envs.VLLM_BATCH_INVARIANT
                and hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)
            )
        else:
            self._use_hc_down_silu_sm100 = False
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        w_up = self.input_mix_weight_up.weight
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        self._use_hc_up_gate_mix_small_m = not batch_invariant and (
            hc_up_gate_mix_small_m_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_tcgen05 = not batch_invariant and (
            hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_triton = not batch_invariant and (
            hc_up_gate_mix_triton_supported(w_up, self.hc_count)
        )
        self._sm100_down_min_m = SM100_DOWN_MIN_M.get(
            (self.hidden_size, self.hc_lowrank), 9
        )
        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
        ):
            # CuTe DSL is imported only where the kernel can run.
            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

            # Covers M <= 32, the largest threshold in _up_gate_mix.
            hc_up_gate_mix_small_m.register_warmup(
                self.hidden_size,
                self.hc_lowrank,
                32,
                w_up.dtype,
                # Processed-weight loading builds the model on meta.
                torch.accelerator.current_device_index(),
            )

    def _hcfuse_mix(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """sm86 patch: (block_input, injection) from the fused kernel, or None
        to take the stock path (other M, bf16 weights, LoRA, batch invariance)."""
        if _HCFUSE is None or envs.VLLM_BATCH_INVARIANT:
            return None
        if not 1 <= xn.shape[0] <= _HCFUSE.MAX_M:
            return None
        down = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        up = self.input_mix_weight_up
        # LoRA wraps the modules (the wrapper has no w8_scale), as do other
        # quant methods: only the w8dense int8 weights are fused.
        if not isinstance(down, (MergedColumnParallelLinear, ReplicatedLinear)):
            return None
        if not isinstance(up, ReplicatedLinear):
            return None
        sd = getattr(down, "w8_scale", None)
        su = getattr(up, "w8_scale", None)
        if sd is None or su is None:
            return None
        n_inj = self.hc_count if self.use_combine else 0
        if not _HCFUSE.supported(
            xn, down.weight, up.weight, self.hc_count, self.hc_lowrank, n_inj
        ):
            return None
        res = _HCFUSE.hc_mix(
            xn, down.weight, sd, up.weight, su, self.hc_count, self.hc_lowrank, n_inj,
            pf=[w] if _PF_MIX and (w := _PF.hint(self)) is not None else None,
            pf_mode=_PF_MIX_MODE,
        )
        if _PF_MIX:  # [l2pf] learn which tagged GEMV follows this mix (none after a final mixer)
            _PF.expect(self if self.use_combine else None)
        _hc_prefetch_next(self, down.weight, up.weight)
        return res

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        num_tokens = xn.shape[0]
        use_sm100 = self._use_hc_down_silu_sm100 and isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        if use_sm100 and num_tokens >= self._sm100_down_min_m:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        cutedsl_max_m = self._sm100_down_min_m - 1 if use_sm100 else MAX_FUSED_M
        if (
            self._use_hc_down_silu
            and not envs.VLLM_BATCH_INVARIANT
            and 1 <= num_tokens <= cutedsl_max_m
        ):
            return hc_down_silu(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        """Up projection, sigmoid gate and gated mean over the HC streams."""
        num_tokens = xn.shape[0]
        w_up = self.input_mix_weight_up.weight
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        sm100 = current_platform.is_device_capability_family(100)
        sm90 = current_platform.is_device_capability(90)

        if not lora and sm100 and self._use_hc_up_gate_mix_tcgen05:
            if num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)

        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        fused = self._hcfuse_mix(xn)
        if fused is not None:
            return hidden_states, *fused

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        fused = self._hcfuse_mix(xn)
        if fused is not None:
            return hidden_states, *fused

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GatedSharedMoEOutput",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
