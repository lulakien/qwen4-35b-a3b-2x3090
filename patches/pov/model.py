# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

from collections.abc import Iterable
from itertools import islice

import os
import sys
import torch
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)
from vllm.model_executor.models.interfaces import (  # [t2w-dflash-taps]
    EagleModelMixin,
    SupportsEagle3,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.utils.torch_utils import aux_stream, current_stream
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import (
    BlockOutput,
    GatedResidual,
    GatedSharedMoEOutput,
    HyperConnectionConfig,
)
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .mega_moe import Qwen4ExpMegaMoeBlock
from .ops.cute_dsl.hc_down_silu import request_hc_down_silu_warmup
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention

# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
# TODO: Delete qwen_... once Transformers 5.18.0 is the minimum required version.
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")

# [pov] Prefill all-reduce overlap. Attention and MoE are built without their internal all-reduce; the
# decoder layer's tail (attn all-reduce -> HC combine/mix -> MoE -> MoE all-reduce) runs inside one
# opaque custom op. For chunks of at least QWEN4_POV_MIN_TOKENS tokens it splits the tokens in two and
# overlaps each half's copy-engine all-reduce (patches/pov/cear.py start/finish) with the other half's
# HC + MoE compute. Smaller batches (decode, CUDA graph capture) take the plain path with the usual
# tensor_model_parallel_all_reduce (hostar / NCCL), so decode numerics are unchanged.
logger = __import__("logging").getLogger(__name__)
_POV = os.environ.get("QWEN4_PREFILL_OVERLAP", "0") == "1"
_POV_MIN_TOKENS = int(os.environ.get("QWEN4_POV_MIN_TOKENS", "1024"))
_LMHEAD_PIPE = [tuple(int(x) for x in p.split("+")) for p in os.environ.get("QWEN4_LMHEAD_PIPE", "").split("/") if p]
_HEADSCREEN = int(os.environ.get("QWEN4_HEADSCREEN", "0"))  # [headscreen] 1 = on
_POV_SPLITS = max(2, int(os.environ.get("QWEN4_POV_SPLITS", "2")))
_POV_LAYERS: dict[str, nn.Module] = {}
# [pov-pipe] Cross-layer pipelining (QWEN4_POV_PIPE=1): the tail also runs the next layer's attention
# HC combine_and_mix per part, right after that part's MoE all-reduce finishes, instead of waiting for
# every part. The next layer then gets (placeholder, mixed block_input, placeholder) and its per-part
# hidden streams / injections through _POV_CARRY, and skips its own combine_and_mix.
_POV_PIPE = _POV and os.environ.get("QWEN4_POV_PIPE", "0") == "1"
_POV_NEXT: dict[str, nn.Module] = {}
_POV_CARRY: dict[str, tuple] = {}
_POV_STATE = {"active": False}
# [pov-split] QWEN4_POV_ATTN_SPLIT=1: GDN layers run their prefill attention per part as well (fused conv
# + chunked scan with the recurrent state handed from part to part, gated norm, out_proj; gdn86 overlay's
# pov_attn_part) and start each part's attention all-reduce as soon as its out_proj is done, so part i+1's
# attention overlaps part i's transfer. Under QWEN4_POV_PIPE the previous layer's tail runs part i of the
# next GDN layer's attention (in_proj included) right after part i's HC mix, before it waits for part
# i+1's MoE all-reduce. Part bounds sit on the 64-token FLA chunk grid. One prefill sequence per step only
# (pov_split_metadata); anything else takes the unsplit path. _POV_ATTN: layer -> its running split.
_POV_SPLIT = _POV and os.environ.get("QWEN4_POV_ATTN_SPLIT", "0") == "1"
# QWEN4_POV_ATTN_SPLIT_QSA=1 (with the above): QSA layers too, by query parts (_pov_qsa_forward)
_POV_SPLIT_QSA = _POV_SPLIT and os.environ.get("QWEN4_POV_ATTN_SPLIT_QSA", "0") == "1"
# [pov-pre] QWEN4_POV_PRE_QSA=1 (with QWEN4_POV_PIPE): the tail also computes the next QSA layer's fused
# qkv+indexer projection per part (like QWEN4_POV_PRE for GDN in_proj); layer -> its projection.
_POV_PRE_QSA = _POV_PIPE and os.environ.get("QWEN4_POV_PRE_QSA", "0") == "1"
_POV_QSA_PRE: dict[str, torch.Tensor] = {}
_POV_ATTN: dict[str, dict] = {}
_POV_SPLIT_SEEN: set = set()
# [hcsp] QWEN4_POV_HCSP=1 (needs QWEN4_POV_PIPE): the hyper-connection work (combine, norm, down/up GEMMs, gate mix)
# is replicated math - without this both ranks run it on every token. Here each rank keeps the residual streams of
# its own rows of every part only: each per-part all-reduce becomes a reduce-scatter (peer rows out, own rows in),
# the HC mix runs on the own rows, and the mixed block input is all-gathered (same PCIe bytes in total). The HC
# kernels run on their own stream, so part i's reduce-scatter + mix + all-gather overlap part i+1's attention / MoE.
# Active from the first pipelined layer to the last; the last layer's tail gathers the streams again.
# QWEN4_POV_HCSP_FRAC: rank 0's share of the rows (balances the two GPUs), rounded to QWEN4_POV_HCSP_ALIGN rows.
_POV_HCSP = _POV_PIPE and os.environ.get("QWEN4_POV_HCSP", "0") == "1"
_POV_HCSP_FRAC = float(os.environ.get("QWEN4_POV_HCSP_FRAC", "0.5"))
_POV_HCSP_ALIGN = int(os.environ.get("QWEN4_POV_HCSP_ALIGN", "128"))
_POV_HCSP_PRIO = int(os.environ.get("QWEN4_POV_HCSP_PRIO", "-1"))
_POV_HCSP_FUSED = os.environ.get("QWEN4_POV_HCSP_FUSED", "1") == "1"
_POV_MOESUM = os.environ.get("QWEN4_POV_MOESUM", "0") == "1"
_POV_SP: dict[str, dict] = {}  # layer -> {"hs", "inj", "bi", "mlp"} per part, see _sp_hc
_POV_SP_STREAM: list = [None]
# QWEN4_POV_HCSP_STREAM=1: every HC mix on its own (high-priority) stream. 0: on the main stream, issued at a fixed
# point inside the next part's work (after in_proj, or between the two Marlin GEMMs: ~1 ms in, when the
# reduce-scatter has landed), since a Marlin launch holds every SM for ~0.8 ms and a second stream waits for it
# between any two of its kernels. The mix that overlaps the long QSA kernel stays on the HC stream either way.
_POV_HCSP_STREAM = os.environ.get("QWEN4_POV_HCSP_STREAM", "0") == "1"
_POV_HCSP_MID = os.environ.get("QWEN4_POV_HCSP_MID", "1") == "1"  # debugging: 0 = no mix between the Marlin GEMMs
_POV_HCSP_SIDE = os.environ.get("QWEN4_POV_HCSP_SIDE", "1") == "1"  # debugging: 0 = no HC-stream mix at QSA either
_POV_SP_JOBS: list = []
# [pfcfg] QWEN4_POV_FINALMIX=1 (needs QWEN4_POV_HCSP): the final hyper-connection mixer runs on each rank's own rows too
# (reduce-scatter -> mix -> all-gather of the single mixed stream) instead of gathering the 4 residual streams first.
# Off by itself when something needs the gathered streams (the MTP drafter's hidden buffer: general profile).
_POV_FINALMIX = _POV_HCSP and os.environ.get("QWEN4_POV_FINALMIX", "0") == "1"
_POV_FINAL: dict = {"mixer": None, "x": None}
# [pfcfg] QWEN4_POV_EARLY_PLE=1: the n-gram rows are looked up while the token embedding's all-reduce is on the wire,
# and their own all-reduce starts right after it instead of when the PLE layer needs them.
_POV_EARLY_PLE = _POV and os.environ.get("QWEN4_POV_EARLY_PLE", "0") == "1"


def _ple_early_reduce(embedding: nn.Module, n: int) -> None:
    """[pfcfg] Start the all-reduce of the prefetched n-gram rows (one owner per row, FP8 bytes) now, ordered after the
    lookup on its own stream; the PLE layer's _reduce_etp_embeddings() then only finishes it. Same bytes either way."""
    embedding.__dict__.pop("_reduce_etp_embeddings", None)
    ce = _pov_ce()
    buf, st = embedding._prefetch_buffer, embedding._prefetch_stream
    if ce is None or buf is None or st is None or embedding.tp_size != 2 or embedding.etp_data_parallel_size != 1:
        return
    if buf.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2) or not embedding.reduce_results:
        return
    src = buf[:n].view(torch.int8)
    if not ce.eligible(src):
        return
    with torch.cuda.stream(st):
        handle = ce.start(src)
    handle[0].record_stream(torch.cuda.current_stream())  # allocated on the lookup stream, read on this one

    def finish(embeddings: torch.Tensor) -> torch.Tensor:
        embedding.__dict__.pop("_reduce_etp_embeddings", None)
        if embeddings.data_ptr() != src.data_ptr() or embeddings.numel() != src.numel():
            raise RuntimeError("early PLE all-reduce does not match the rows the PLE layer asked for")
        return ce.finish(handle).view(embeddings.shape).view(embeddings.dtype)

    embedding.__dict__["_reduce_etp_embeddings"] = finish


def _sp_poll() -> None:
    """[hcsp] Issue the deferred HC mixes here, on the current stream."""
    while _POV_SP_JOBS:
        _POV_SP_JOBS.pop(0)()


def _sp_issue(job, side: bool = False) -> None:
    """[hcsp] Run an HC mix job(stream) on the HC stream now, or defer it to the next _sp_poll()."""
    if side or _POV_HCSP_STREAM:
        _sp_poll()  # keep the collectives in order
        job(True)
    else:
        _POV_SP_JOBS.append(lambda: job(False))


def _pov_bounds(n: int) -> list[tuple[int, int]]:
    step = -(-n // _POV_SPLITS)
    if _POV_SPLIT:
        step += -step % 64  # FLA chunk grid
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def _pov_ce():
    from vllm.distributed.parallel_state import get_tp_group

    return getattr(get_tp_group().device_communicator, "ce_ar", None)


def _sp_rows(a: int, b: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """[hcsp] (own rows, peer rows) of part [a, b), relative to a."""
    from vllm.distributed.parallel_state import get_tp_group

    n = b - a
    k = round(n * _POV_HCSP_FRAC / _POV_HCSP_ALIGN) * _POV_HCSP_ALIGN
    k = min(max(k, 1), n - 1)
    halves = ((0, k), (k, n))
    rank = get_tp_group().rank_in_group
    return halves[rank], halves[1 - rank]


def _sp_weight(mod: nn.Module) -> torch.Tensor | None:
    """[hcsp] bf16 weight of a plain replicated linear (w8dense: dequantized), None for anything else (LoRA, ...)."""
    if type(mod).__name__ not in ("ReplicatedLinear", "MergedColumnParallelLinear"):
        return None
    w = getattr(mod, "weight", None)
    if w is None or getattr(mod, "bias", None) is not None:
        return None
    if w.dtype == torch.int8 and hasattr(mod, "w8_scale"):
        from vllm.models.qwen4_exp.nvidia import low_latency_gemm as llg

        return llg._W8.dequant(w, mod.w8_scale)
    return w if w.dtype == torch.bfloat16 else None


def _sp_stream(device: torch.device) -> torch.cuda.Stream:
    if _POV_SP_STREAM[0] is None:
        _POV_SP_STREAM[0] = torch.cuda.Stream(device, priority=_POV_HCSP_PRIO)
    return _POV_SP_STREAM[0]


def _sp_new(rows, n: int, like: torch.Tensor) -> dict:
    """[hcsp] State of a layer with row-sharded streams: per part streams, injection, all-gather handles of the
    attention mix ("bi", into the whole-chunk buffer "x") and of the MLP mix ("mlp")."""
    with torch.cuda.stream(_sp_stream(like.device)):
        x = like.new_empty(n, like.shape[1])
    k = len(rows)
    return {"hs": [None] * k, "inj": [None] * k, "bi": [None] * k, "mlp": [None] * k, "rows": rows, "x": x,
            "used": [()] * k}


def _sp_hc(hc, hs: torch.Tensor, inj: torch.Tensor, rs, ce, rows, last: bool, out=None, side=True):
    """[hcsp] On the HC stream: finish the reduce-scatter `rs` of the pending block output, combine it into this
    rank's residual streams, mix, and start the all-gather of the mixed block input. Per row the same math as
    GatedResidual.combine_and_mix; QWEN4_POV_HCSP_FUSED=1 folds the reduce-scatter's add into the combine and the
    gate mix into the up GEMM (both bit-identical, hcsp_ops.py). `last`: the last part of this mix (the dequantized
    weights are kept between the parts). The all-gather handle keeps every tensor read here alive (cear.py has the
    lifetime rule). `side`: on the HC stream, else on the current one. Returns (streams, injection, all-gather handle)."""
    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops

    own, peer = rows
    with torch.cuda.stream(_sp_stream(hs.device) if side else None):
        # First of all: this waits for the main stream. Until then nothing may run on the HC stream, not even the
        # weight dequantization below - its buffer can be a block the main stream has not finished with.
        (part, got), used = ce.finish_rs(rs, add=False)
        weights = None
        if _POV_HCSP_FUSED:
            weights = hc.__dict__.pop("_sp_w", None)
            if weights is not None and not side:
                # part 0 may have dequantized them on the HC stream (QSA); usually already waited for by _sp_take
                torch.cuda.current_stream().wait_stream(_sp_stream(hs.device))
            if weights is None:
                down_proj = hc.input_mix_weight_down_block_inject if hc.use_combine else hc.input_mix_weight_down
                weights = (_sp_weight(down_proj), _sp_weight(hc.input_mix_weight_up))
            if not last:
                hc.__dict__["_sp_w"] = weights
            if weights[0] is None or weights[1] is None:
                weights = None
        if out is None:
            out = hs.new_empty(own[1] - own[0] + peer[1] - peer[0], hc.hidden_size)
        mine = out[own[0]:own[1]]
        if weights is not None:
            from vllm.models.qwen4_exp.nvidia.ops import hcsp_ops

            hs2, xn = hcsp_ops.combine_norm_sum(
                hs, part, got, inj, hc.hc_norm.weight, hc.config.rms_norm_eps, hc.hc_count
            )
            down = hcsp_ops.mm_rows(xn, weights[0])
            if hc.use_combine:
                lowrank, inj2, _ = down.split([hc.hc_lowrank, hc.hc_count, hc.pad_size], dim=-1)
            else:  # [pfcfg] final mixer: no injection
                lowrank, inj2 = down, None
            hcsp_ops.up_gate_mix(hc_ops.hc_silu(lowrank, hc.hc_count), xn, weights[1], mine)
        else:
            hs2, xn = hc_ops.hc_combine_norm(
                hs, got.add_(part), inj, hc.hc_norm.weight, hc.config.rms_norm_eps, hc.hc_count
            )
            lowrank, inj2 = hc._down_and_inject(xn)
            gate = hc.input_mix_weight_up(lowrank)
            # hc_gate_mix() straight into this rank's rows of the gathered buffer
            hc_ops._hc_gate_mix_kernel[(gate.shape[0], -(-hc.hidden_size // 512))](
                xn, gate, mine, xn.stride(0), gate.stride(0), out.stride(0),
                gate.shape[1], hc.hc_count, 512, launch_pdl=False,
            )
        return hs2, inj2, ce.start_ag(out, own, peer, (*used, hs, inj))


def _sp_mlp(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """[hcsp] layer.mlp(x) with the routed sum, the shared expert's sigmoid gate and their add in one kernel
    (QWEN4_POV_MOESUM=1; fp32 without the two intermediate bf16 roundings, as stock vLLM does at TP1). Needs the
    moefast overlay's marlin_moe.py; anything unexpected takes layer.mlp."""
    mm = sys.modules.get("vllm.model_executor.layers.fused_moe.experts.marlin_moe")
    if _POV_HCSP_MID and _POV_SP_JOBS and mm is not None and hasattr(mm, "PREFILL_MID"):
        mm.PREFILL_MID[0] = _sp_poll
        try:
            return _sp_mlp_run(layer, x, mm)
        finally:
            mm.PREFILL_MID[0] = None
    return _sp_mlp_run(layer, x, mm)


def _sp_mlp_run(layer: nn.Module, x: torch.Tensor, mm) -> torch.Tensor:
    mlp = layer.mlp
    runner = mlp.experts
    shared = getattr(mlp, "shared_expert", None)
    if (
        not _POV_MOESUM or mm is None or not hasattr(mm, "PREFILL_SUM") or shared is None
        or getattr(runner, "_shared_experts", None) is None or runner.gate is None or runner._fse_fuse_gate
        or runner.routed_output_transform is not None or runner.routed_scaling_factor != 1.0
        or runner.routed_experts.quant_method.is_monolithic or runner.moe_config.dp_size > 1
        or getattr(shared, "expert_gate", None) is None
    ):
        return mlp(x)
    from vllm.models.qwen4_exp.nvidia.ops import hcsp_ops

    runner.routed_experts._ensure_moe_quant_config_init()
    out, gate = mlp._ungated_shared_expert(x)
    logits, _ = runner.gate(x)
    weights, ids = runner.router.select_experts(
        hidden_states=x, router_logits=logits,
        topk_indices_dtype=runner._quant_method.topk_indices_dtype, input_ids=None,
    )
    fused = []

    def moe_sum(routed, _):
        # not into the given output: that is vLLM's MoE workspace, which the next part's MoE overwrites while this
        # part's reduce-scatter still reads it
        fused.append(hcsp_ops.moe_sum_shared(routed, out, gate, torch.empty_like(x)))

    mm.PREFILL_SUM[0] = moe_sum
    try:
        routed = runner.routed_experts.forward_modular(x=x, topk_weights=weights, topk_ids=ids)
    finally:
        mm.PREFILL_SUM[0] = None
    return fused[0] if fused else routed + out * torch.sigmoid(gate)


def _sp_mix(hc, src: dict, dst: dict, slot: str, i: int, x: torch.Tensor, ce, out=None, side: bool = False) -> None:
    """[hcsp] Part i's block output x is ready: start its reduce-scatter and issue the HC mix that consumes it.
    Streams come from src, results go to dst ("hs", "inj" and the all-gather handle in dst[slot])."""
    _sp_poll()
    rows = src["rows"][i]
    rs = ce.start_rs(x, *rows, keep=src["used"][i])
    hs, inj = src["hs"][i], src["inj"][i]
    src["used"][i], src["hs"][i], src["inj"][i] = (), None, None

    def job(on_side: bool) -> None:
        dst["hs"][i], dst["inj"][i], dst[slot][i] = _sp_hc(
            hc, hs, inj, rs, ce, rows, i + 1 == len(src["rows"]), out, on_side
        )

    _sp_issue(job, side)


def _sp_take(sp: dict, slot: str, i: int, ce) -> torch.Tensor:
    """[hcsp] The all-gathered mix of part i, ready on the current stream."""
    if sp[slot][i] is None:
        _sp_poll()
    x, sp["used"][i] = ce.finish_ag(sp[slot][i])
    sp[slot][i] = None
    return x


def _sp_after_attn(layer: nn.Module, sp: dict, i: int, out: torch.Tensor, ce, side: bool = False) -> None:
    """[hcsp] Part i of `layer`'s attention output is ready: reduce-scatter it and issue the MLP mix."""
    _sp_mix(layer.mlp_hyper_connection, sp, sp, "mlp", i, out, ce, side=side)


def _sp_tail(layer: nn.Module, layer_name: str, sp: dict, attn_partial: torch.Tensor, split, bounds, ce):
    """[hcsp] _pov_tail for a layer whose residual streams are sharded by rows."""
    n = attn_partial.shape[0]
    if split is None:  # attention ran unsplit
        for i, (a, b) in enumerate(bounds):
            _sp_after_attn(layer, sp, i, attn_partial[a:b], ce)
    nxt = _POV_NEXT.get(layer_name) if _POV_STATE["active"] else None
    if nxt is not None:
        nsp = _sp_new(sp["rows"], n, attn_partial)
        for i, (a, b) in enumerate(bounds):
            m_i = _sp_mlp(layer, _sp_take(sp, "mlp", i, ce))
            _sp_mix(nxt.attn_hyper_connection, sp, nsp, "bi", i, m_i, ce, nsp["x"][a:b])
        return _sp_next_attn(nxt, nsp, n, attn_partial, bounds, ce)
    if _POV_FINAL["mixer"] is not None:
        # [pfcfg] last layer: the final mixer on the own rows, like any other mix; Qwen4ExpModel.forward takes "x"
        nsp = _sp_new(sp["rows"], n, attn_partial)
        torch.cuda.current_stream().wait_stream(_sp_stream(attn_partial.device))  # nsp["x"] is a recycled HC-stream block
        for i, (a, b) in enumerate(bounds):
            m_i = _sp_mlp(layer, _sp_take(sp, "mlp", i, ce))
            _sp_mix(_POV_FINAL["mixer"], sp, nsp, "bi", i, m_i, ce, nsp["x"][a:b])
        for i in range(len(bounds)):
            _sp_take(nsp, "bi", i, ce)
        torch.cuda.current_stream().wait_stream(ce.send_stream)  # the last all-gather's D2H copies
        _POV_FINAL["x"] = nsp["x"]
        return attn_partial, attn_partial, attn_partial  # placeholders
    # last pipelined layer: gather the residual streams while the MoE runs, then return whole tensors
    _sp_poll()
    width = sp["hs"][0].shape[1]
    with torch.cuda.stream(_sp_stream(attn_partial.device)):
        full = attn_partial.new_empty(n, width)
        full_inj = attn_partial.new_empty(n, sp["inj"][0].shape[1])
    handles, moe = [], []
    st = _sp_stream(attn_partial.device)
    st.wait_stream(torch.cuda.current_stream())  # same rule: the copies below write recycled blocks
    for i, (a, b) in enumerate(bounds):
        own, peer = sp["rows"][i]
        with torch.cuda.stream(_sp_stream(attn_partial.device)):
            full[a + own[0]:a + own[1]].copy_(sp["hs"][i])
            full_inj[a + own[0]:a + own[1]].copy_(sp["inj"][i])
            handles.append(ce.start_ag(full[a:b], own, peer))
            handles.append(ce.start_ag(full_inj[a:b], own, peer))
        handles.append((sp["hs"][i], sp["inj"][i]))
        x = _sp_take(sp, "mlp", i, ce)
        handles.append(x)
        moe.append(ce.start(_sp_mlp(layer, x)))
    moe = torch.cat([ce.finish(h) for h in moe])
    for h in handles:  # past these waits everything held in `handles` can go
        if isinstance(h, tuple) and len(h) == 3:
            ce.finish_ag(h)
    return full, moe, full_inj


def _sp_next_attn(nxt: nn.Module, nsp: dict, n: int, like: torch.Tensor, bounds, ce):
    """[hcsp] The part of the tail that feeds the next layer's attention from the all-gathered mixes."""
    name = nxt._pov_name
    _POV_SP[name] = nsp
    _POV_CARRY[name] = (None, None, bounds)
    sp = _pov_split_begin(nxt, like)
    qpre = _pov_qsa_pre_alloc(nxt, n, like)
    for i in range(len(bounds)):
        if i and qpre is not None and not _POV_HCSP_STREAM:
            # nothing else can fill the wait for this part's all-gather: project the own rows meanwhile
            _sp_poll()
            a = bounds[i][0]
            x = nsp["bi"][i][0]
            for k, (u, v) in enumerate(nsp["rows"][i]):  # own rows, then the peer's
                if k:
                    _sp_take(nsp, "bi", i, ce)
                _pov_linear_into(nxt.self_attn.qkv_proj, x[u:v], qpre[a + u:a + v])
            continue
        bi_i = _sp_take(nsp, "bi", i, ce)
        if sp is not None:
            _pov_split_part(nxt, sp, i, bi_i, nsp)
        elif qpre is not None:
            a, b = bounds[i]
            _pov_linear_into(nxt.self_attn.qkv_proj, bi_i, qpre[a:b])
            _sp_poll()
    x, nsp["x"] = nsp["x"], None
    if qpre is not None:
        _POV_QSA_PRE[name] = qpre
    if sp is not None:
        sp["bi"] = x
        _POV_ATTN[name] = sp
        return like, sp["out"], x
    return like, x, x


def _pov_tail(
    hidden_states: torch.Tensor,
    attn_partial: torch.Tensor,
    injection: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.distributed import tensor_model_parallel_all_reduce as all_reduce

    layer = _POV_LAYERS[layer_name]
    mlp_hc = layer.mlp_hyper_connection
    moe_partial = layer._pov_moe_partial
    n = attn_partial.shape[0]
    bounds = _pov_bounds(n)
    ce = _pov_ce() if n >= _POV_MIN_TOKENS else None
    # [pov-pipe] the previous layer's tail already mixed this layer's input per part
    carry = _POV_CARRY.pop(layer_name, None)
    # [pov-split] this layer's attention ran per part; its all-reduces are already in flight
    split = _POV_ATTN.pop(layer_name, None)
    plain = ce is None or not all(ce.eligible(attn_partial[a:b]) for a, b in bounds)
    if split is not None and (plain or split["bounds"] != bounds
                              or split["out"].data_ptr() != attn_partial.data_ptr()):
        raise RuntimeError(f"pov-split: {layer_name} split attention does not match its tail")
    sp_in = _POV_SP.pop(layer_name, None)
    if sp_in is not None:  # [hcsp]
        if plain or carry is None or carry[2] != bounds or not moe_partial:
            raise RuntimeError(f"hcsp: {layer_name} got sharded streams it cannot continue")
        return _sp_tail(layer, layer_name, sp_in, attn_partial, split, bounds, ce)
    if carry is not None and (plain or carry[2] != bounds):
        hidden_states, injection = torch.cat(carry[0]), torch.cat(carry[1])
        carry = None
    if plain:
        attn_out = all_reduce(attn_partial)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        mlp_out = layer.mlp(block_input)
        if moe_partial:
            mlp_out = all_reduce(mlp_out)
        return hidden_states, mlp_out, injection

    # Start order (every attn part, then moe part i once attn part i is done) must match on both
    # ranks; at most 2 * splits calls share the slot ring, see cear.SLOTS.
    if split is not None:
        attn_h = split["h"]
    else:
        attn_h = [ce.start(attn_partial[a:b]) for a, b in bounds]
    hs, moe, inj = [], [], []
    nxt = _POV_NEXT.get(layer_name) if _POV_STATE["active"] and moe_partial else None
    nsp = None
    if nxt is not None and _POV_HCSP and _T2W_TAP_MODE == "mix" and nxt._pov_moe_partial:
        # [hcsp] shard the residual streams by rows from the next layer's attention mix on
        nsp = _sp_new([_sp_rows(a, b) for a, b in bounds], n, attn_partial)
    for i, ((a, b), h) in enumerate(zip(bounds, attn_h)):
        hs_i, bi_i, inj_i = mlp_hc.combine_and_mix(
            carry[0][i] if carry else hidden_states[a:b],
            ce.finish(h),
            carry[1][i] if carry else injection[a:b],
        )
        m_i = layer.mlp(bi_i)
        if nsp is not None:
            own = nsp["rows"][i][0]
            src = {"hs": {i: hs_i[own[0]:own[1]]}, "inj": {i: inj_i[own[0]:own[1]]}, "used": {i: ()},
                   "rows": nsp["rows"]}
            _sp_mix(nxt.attn_hyper_connection, src, nsp, "bi", i, m_i, ce, nsp["x"][a:b])
            continue
        hs.append(hs_i)
        inj.append(inj_i)
        moe.append(ce.start(m_i) if moe_partial else m_i)
    if nsp is not None:
        return _sp_next_attn(nxt, nsp, n, attn_partial, bounds, ce)
    if nxt is not None:
        # [pov-pipe] mix part i into the next layer's attention input as soon as its MoE all-reduce
        # lands, so part i+1's transfer overlaps part i's HC work (per-token math, same kernels).
        attn_hc = nxt.attn_hyper_connection
        # [pov-split] part i of the next GDN layer's attention right after its HC mix
        sp = _pov_split_begin(nxt, attn_partial)
        pre = None if sp is not None else _pov_pre_alloc(nxt, n, attn_partial)
        qpre = _pov_qsa_pre_alloc(nxt, n, attn_partial)
        hs2, bi2, inj2 = [], [], []
        for i, h in enumerate(moe):
            hs_i, bi_i, inj_i = attn_hc.combine_and_mix(hs[i], ce.finish(h), inj[i])
            if sp is not None:
                _pov_split_part(nxt, sp, i, bi_i)
            elif pre is not None:
                a, b = bounds[i]
                la = nxt.linear_attn
                _pov_linear_into(la.in_proj_qkvz, bi_i, pre[0][a:b])
                _pov_linear_into(la.in_proj_ba, bi_i, pre[1][a:b])
            elif qpre is not None:
                a, b = bounds[i]
                _pov_linear_into(nxt.self_attn.qkv_proj, bi_i, qpre[a:b])
            hs2.append(hs_i)
            bi2.append(bi_i)
            inj2.append(inj_i)
        if pre is not None:
            nxt.linear_attn._pov_pre = pre
        if qpre is not None:
            _POV_QSA_PRE[nxt._pov_name] = qpre
        _POV_CARRY[nxt._pov_name] = (hs2, inj2, bounds)
        # hidden_states / injection travel as parts in _POV_CARRY; the returned ones are placeholders
        if sp is not None:
            # the next layer skips its attention; its block input is only read by an aux tap (dflash2)
            sp["bi"] = bi2
            _POV_ATTN[nxt._pov_name] = sp
            return hs2[0], sp["out"], inj2[0]
        return hs2[0], torch.cat(bi2), inj2[0]
    if moe_partial:
        moe = [ce.finish(h) for h in moe]
    return torch.cat(hs), torch.cat(moe), torch.cat(inj)


_POV_PRE = _POV_PIPE and os.environ.get("QWEN4_POV_PRE", "0") == "1"


def _pov_pre_alloc(nxt: nn.Module, n: int, like: torch.Tensor):
    """[pov-pre] Output buffers for the next GDN layer's input projections, filled per part in the
    tail and consumed by its forward_cuda (gdn86 overlay), or None when not applicable."""
    if not _POV_PRE or nxt.layer_type != "linear_attention":
        return None
    la = nxt.linear_attn
    if getattr(la, "_forward_method", None) is None or la._forward_method.__name__ != "forward_cuda":
        return None
    if not hasattr(la, "_pov_pre"):  # only the gdn86 overlay's forward_cuda consumes it
        return None
    for m in (la.in_proj_qkvz, la.in_proj_ba):
        if getattr(m, "bias", None) is not None or getattr(m, "weight", None) is None:
            return None
    return (
        like.new_empty((n, la.in_proj_qkvz.weight.shape[0])),
        like.new_empty((n, la.in_proj_ba.weight.shape[0])),
    )


def _pov_linear_into(mod: nn.Module, x: torch.Tensor, out: torch.Tensor) -> None:
    """out = mod(x) for an unbiased linear, written straight into a row slice (no cat afterwards).
    Same GEMM as the prefill path: w8dense dequantizes and calls cuBLAS, bf16 calls cuBLAS."""
    w = mod.weight
    if w.dtype == torch.int8 and hasattr(mod, "w8_scale"):
        from vllm.models.qwen4_exp.nvidia import low_latency_gemm as llg

        torch.mm(x, llg._W8.dequant(w, mod.w8_scale).t(), out=out)
    elif w.dtype == x.dtype and x.shape[0] > 64:
        torch.mm(x, w.t(), out=out)
    else:
        out.copy_(mod(x)[0])


def _pov_split_begin(layer: nn.Module, like: torch.Tensor, pre=None) -> dict | None:
    """[pov-split] Buffers and metadata to run `layer`'s GDN attention per part this step, or None when
    it cannot: not a GDN pov layer, not exactly one prefill sequence, parts not on the copy engines.
    `like` is any (num_tokens, hidden) activation; `pre` the in_proj outputs if already computed."""
    if not _POV_SPLIT or layer.layer_type != "linear_attention":
        return None
    n = like.shape[0]
    la = layer.linear_attn
    if n < _POV_MIN_TOKENS or not hasattr(la, "pov_attn_part"):  # pov_attn_part: gdn86 overlay
        return None
    if getattr(la, "_forward_method", None) is None or la._forward_method.__name__ != "forward_cuda":
        return None
    for m in (la.in_proj_qkvz, la.in_proj_ba, la.out_proj):
        if getattr(m, "bias", None) is not None or getattr(m, "weight", None) is None:
            return None
    ce = _pov_ce()
    if ce is None:
        return None
    bounds = _pov_bounds(n)
    out = like.new_empty((n, la.out_proj.weight.shape[0]))
    if out.shape != like.shape or not all(ce.eligible(out[a:b]) for a, b in bounds):
        return None
    if pre is None or pre[0].shape[0] != n:
        pre = (
            like.new_empty((n, la.in_proj_qkvz.weight.shape[0])),
            like.new_empty((n, la.in_proj_ba.weight.shape[0])),
        )
        projected = False
    else:
        projected = True
    md = la.pov_split_metadata(pre[0])
    if md is None:
        return None
    st = {"md": md, "qkvz": pre[0], "ba": pre[1], "projected": projected, "out": out, "ce": ce,
          "bounds": bounds, "h": [], "state": None}
    la.pov_split_init(st, md)
    if not _POV_SPLIT_SEEN:
        _POV_SPLIT_SEEN.add(layer._pov_name)
        print(f"[pov-split] first split attention: {layer._pov_name} n={n} bounds={bounds}", flush=True)
    return st


def _pov_split_part(layer: nn.Module, st: dict, i: int, x: torch.Tensor, hcsp=None) -> None:
    """[pov-split] Part i of `layer`'s GDN attention: in_proj of the part's rows x (unless already
    projected), the attention core, out_proj into the part's rows, then start its all-reduce."""
    la = layer.linear_attn
    a, b = st["bounds"][i]
    if not st["projected"]:
        _pov_linear_into(la.in_proj_qkvz, x, st["qkvz"][a:b])
        _pov_linear_into(la.in_proj_ba, x, st["ba"][a:b])
    if hcsp is not None:
        _sp_poll()
    y = la.pov_attn_part(st["md"], st, a, b)
    _pov_linear_into(la.out_proj, y, st["out"][a:b])
    if hcsp is not None:  # [hcsp] reduce-scatter + MLP mix of these rows instead of an all-reduce
        _sp_after_attn(layer, hcsp, i, st["out"][a:b], st["ce"])
        return
    st["h"].append(st["ce"].start(st["out"][a:b]))


def _pov_split_layer(layer: nn.Module, block_input: torch.Tensor) -> torch.Tensor | None:
    """[pov-split] The layer's own GDN attention per part (no previous tail ran it). Returns the
    attention output (all-reduces in flight, finished by the tail) or None for the unsplit path."""
    la = layer.linear_attn
    pre = getattr(la, "_pov_pre", None)
    st = _pov_split_begin(layer, block_input, pre)
    if st is None:
        return None
    la._pov_pre = None
    for i, (a, b) in enumerate(st["bounds"]):
        _pov_split_part(layer, st, i, block_input[a:b], _POV_SP.get(layer._pov_name))
    _POV_ATTN[layer._pov_name] = st
    return st["out"]


def _pov_qsa_split_ok(layer: nn.Module, like: torch.Tensor):
    """[pov-split] (ops module, copy-engine all-reduce, bounds, output buffer) when the QSA layer can
    split this step, else None."""
    qsa = layer.self_attn
    n = like.shape[0]
    if not _POV_SPLIT_QSA or n < _POV_MIN_TOKENS:
        return None
    from vllm.models.qwen4_exp.nvidia.ops import qsa as ops

    if (
        not hasattr(ops, "_POV_ROWS")  # qsa86 overlay's row hook
        or getattr(qsa.o_proj, "bias", None) is not None
        or getattr(qsa.o_proj, "weight", None) is None
    ):
        return None
    ce = _pov_ce()
    if ce is None:
        return None
    bounds = _pov_bounds(n)
    out = like.new_empty((n, qsa.o_proj.weight.shape[0]))
    if out.shape != like.shape or not all(ce.eligible(out[a:b]) for a, b in bounds):
        return None
    return ops, ce, bounds, out


def _pov_qsa_forward(
    layer: nn.Module, block_input: torch.Tensor, positions: torch.Tensor, qkv=None
) -> torch.Tensor | None:
    """Qwen4ExpQSAAttention.forward (same calls), optionally from the qkv(+indexer) projection the
    previous layer's tail computed per part ([pov-pre], qkv), and [pov-split] with the sparse attention
    + o_proj per query part: rows are independent once the indexer has selected (the whole chunk's K/V
    is written first), and each part's all-reduce starts right after its o_proj (qsa86's row hook).
    Returns None when there is nothing to do here (no qkv, cannot split): the caller runs the layer."""
    qsa = layer.self_attn
    n = block_input.shape[0]
    if not isinstance(qsa, Qwen4ExpQSAAttention):
        return None
    split = _pov_qsa_split_ok(layer, block_input)
    if split is None and qkv is None:
        return None
    if qkv is None:
        qkv, _ = qsa.qkv_proj(block_input)
    if qsa.fuse_indexer_projection:
        qkv, projected_qk = qkv.split(
            [2 * qsa.q_size + 2 * qsa.kv_size, qsa.index_qk_size], dim=-1
        )
    else:
        projected_qk, _ = qsa.indexer.index_qk_proj(block_input)
    if not qsa.use_fused_qsa_prepare:
        q, k, v, gate = qsa._project_qkv_gate(qkv, positions)
        query = q.view(n, qsa.num_heads, qsa.head_dim)
        key = k.view(n, qsa.num_kv_heads, qsa.head_dim)
        value = v.view(n, qsa.num_kv_heads, qsa.head_dim)
    else:
        query = key = value = gate = None
    attn_output = qkv.new_empty(n, qsa.num_heads, qsa.head_dim)
    flat = attn_output.view(n, -1)
    if split is None:
        qsa._run_qsa(projected_qk, positions, query, key, value, attn_output, gate, qkv)
        return qsa.o_proj(flat)[0]
    ops, ce, bounds, out = split
    handles: list = []
    hcsp = _POV_SP.get(layer._pov_name)  # [hcsp] sharded residual streams: reduce-scatter + MLP mix per part

    def project_and_send(a: int, b: int) -> None:
        _pov_linear_into(qsa.o_proj, flat[a:b], out[a:b])
        if hcsp is not None:
            # the next range is one ~5 ms kernel of short CTAs: mix beside it on the HC stream
            _sp_after_attn(layer, hcsp, len(handles), out[a:b], ce, side=_POV_HCSP_SIDE and b < n)
            handles.append(None)
            return
        handles.append(ce.start(out[a:b]))

    ops._POV_ROWS = (n, bounds, project_and_send)
    try:
        qsa._run_qsa(projected_qk, positions, query, key, value, attn_output, gate, qkv)
    finally:
        ops._POV_ROWS = None
    if not handles:  # the hook did not fire (decode rows in the batch, another kernel path)
        return qsa.o_proj(flat)[0]
    if len(handles) != len(bounds):
        raise RuntimeError("pov-split: QSA row hook ran a partial split")
    _POV_ATTN[layer._pov_name] = {"out": out, "bounds": bounds, "h": handles}
    if "qsa" not in _POV_SPLIT_SEEN:
        _POV_SPLIT_SEEN.add("qsa")
        print(f"[pov-split] first split QSA attention: {layer._pov_name} n={n} bounds={bounds}", flush=True)
    return out


def _pov_qsa_pre_alloc(nxt: nn.Module, n: int, like: torch.Tensor):
    """[pov-pre] (QWEN4_POV_PRE_QSA=1) Output buffer for the next QSA layer's fused qkv+indexer
    projection, filled per part in the tail and consumed by _pov_qsa_forward, or None."""
    if not _POV_PRE_QSA or nxt.layer_type not in _QSA_LAYER_TYPES:
        return None
    qsa = nxt.self_attn
    if not isinstance(qsa, Qwen4ExpQSAAttention) or not qsa.fuse_indexer_projection:
        return None
    m = qsa.qkv_proj
    if getattr(m, "bias", None) is not None or getattr(m, "weight", None) is None:
        return None
    return like.new_empty((n, m.weight.shape[0]))


def _pov_tail_fake(
    hidden_states: torch.Tensor,
    attn_partial: torch.Tensor,
    injection: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(hidden_states),
        torch.empty_like(attn_partial),
        torch.empty_like(injection),
    )


if _POV:
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="qwen4_pov_tail",
        op_func=_pov_tail,
        fake_impl=_pov_tail_fake,
    )


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return `None` for weights excluded from Qwen4Exp ModelOpt-FP4."""
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its `attn` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent `_k_scale`/`_v_scale` buffers.
    """
    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    # Set during super().__init__ by _run_shared_expert_outside_moe, which a
    # fused shared expert skips.
    defer_shared_add = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        if self.defer_shared_add:
            assert self.shared_expert is not None
            self._shared_stream = (
                None if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM else aux_stream()
            )
            self._shared_events = (torch.cuda.Event(), torch.cuda.Event())
        if self.replicate_shared_expert and not self.is_sequence_parallel:
            # Reduce routed outputs before adding replicated shared outputs.
            # SP then slices the result to avoid summing shared outputs again via RS.
            self.experts.moe_config.skip_final_all_reduce = False
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)

    def _run_shared_expert_outside_moe(self, vllm_config: VllmConfig) -> bool:
        # TP1 only: at larger TP the MoE runner all-reduces the routed and
        # shared partial sums together.
        self.defer_shared_add = (
            self.tp_size == 1
            and self.ep_size == 1
            and not self.is_sequence_parallel
            and vllm_config.parallel_config.data_parallel_size == 1
            # One event pair; the MoE runner keeps one per DBO ubatch.
            and not vllm_config.parallel_config.use_ubatching
            and not is_hc_sequence_parallel_enabled(vllm_config)
            and vllm_config.model_config.hf_text_config.shared_expert_intermediate_size
            > 0
        )
        return self.defer_shared_add

    def _ungated_shared_expert(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mlp = self.shared_expert
        gate_up, _ = mlp.gate_up_proj(x)
        out = maybe_fused_act_quant(mlp.act_fn, gate_up, mlp.down_proj)
        out, _ = mlp.down_proj(out)
        gate, _ = mlp.expert_gate(x)
        return out, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> BlockOutput:
        if not self.defer_shared_add:
            return super().forward(hidden_states, already_sequence_parallel)

        stream = self._shared_stream
        if hidden_states.shape[0] > envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD:
            stream = None
        if stream is not None:
            main = current_stream()
            input_ready, output_ready = self._shared_events
            input_ready.record(main)
            with torch.cuda.stream(stream):
                input_ready.wait(stream)
                shared, shared_gate = self._ungated_shared_expert(hidden_states)
                output_ready.record(stream)
        else:
            shared, shared_gate = self._ungated_shared_expert(hidden_states)
        routed = self.experts(hidden_states=hidden_states, router_logits=hidden_states)
        if stream is not None:
            output_ready.wait(main)
        return GatedSharedMoEOutput(routed, shared, shared_gate)


def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:
    """Compressed blocks selected per query row."""
    return config.indexer_budget // config.indexer_compress_ratio


# [t2w-dflash-taps] DFlash/EAGLE3 aux hidden-state tap
_T2W_TAP_MODE = os.environ.get("QWEN4_DFLASH_TAP", "mix")


def _t2w_aux_tap(
    block_input: torch.Tensor, hyper_hidden: torch.Tensor, hc_count: int
) -> torch.Tensor:
    if _T2W_TAP_MODE == "streams_mean":
        return (
            hyper_hidden.unflatten(-1, (hc_count, -1))
            .float()
            .mean(dim=-2)
            .to(block_input.dtype)
        )
    # clone: block_input can live in a fused-kernel workspace reused later.
    return block_input.clone()


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.layer_idx = extract_layer_index(prefix)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        # [pov] attention and MoE return partial sums; _pov_tail reduces them.
        self._pov = (
            _POV
            and not self.use_hc_sequence_parallel
            and vllm_config.parallel_config.tensor_parallel_size == 2
            and vllm_config.kernel_config.moe_backend not in NATIVE_MEGA_MOE_BACKENDS
        )
        unreduced = self.use_hc_sequence_parallel or self._pov
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
                use_sequence_parallel=self.use_hc_sequence_parallel,
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not unreduced,
                overlap_ba_proj=True,
            )
        elif layer_type in _QSA_LAYER_TYPES:
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not unreduced,
                )
            else:
                if topk_indices_buffer is None:
                    raise ValueError("QSA layers require a shared top-k buffer")
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    topk_indices_buffer=topk_indices_buffer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not unreduced,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        self.mlp: Qwen4ExpSparseMoeBlock | Qwen4ExpMegaMoeBlock
        if vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS:
            self.mlp = Qwen4ExpMegaMoeBlock(vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                reduce_results=not unreduced,
            )
        if self._pov:
            # False when the MoE runner still reduces (e.g. replicated shared expert).
            self._pov_moe_partial = self.mlp.experts.moe_config.skip_final_all_reduce
            self._pov_name = prefix
            _POV_LAYERS[prefix] = self

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        aux_out: list[torch.Tensor] | None = None,  # [t2w-dflash-taps]
    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:
        if prev_block_output is None:
            assert prev_injection is None
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if self._pov and self._pov_name in _POV_CARRY:
            # [pov-pipe] already mixed per part by the previous layer's tail
            block_input, injection = prev_block_output, prev_injection
            if aux_out is not None and _T2W_TAP_MODE == "streams_mean":
                hidden_states = torch.cat(_POV_CARRY[self._pov_name][0])
            if aux_out is not None and self._pov_name in _POV_ATTN:
                # [pov-split] block_input was a placeholder; its parts are in the split state
                block_input = _POV_ATTN[self._pov_name]["bi"]
                if not isinstance(block_input, torch.Tensor):  # [hcsp] has it whole already
                    block_input = torch.cat(block_input)
        elif prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if aux_out is not None:  # [t2w-dflash-taps]
            aux_out.append(
                _t2w_aux_tap(block_input, hidden_states, self.config.hc_count)
            )
        if self.layer_type == "linear_attention":
            attn_out = None
            if (_POV_SPLIT and self._pov and injection is not None
                    and block_input.shape[0] >= _POV_MIN_TOKENS):
                split = _POV_ATTN.get(self._pov_name)
                # [pov-split] run by the previous layer's tail, else per part here (or None: unsplit)
                attn_out = split["out"] if split is not None else _pov_split_layer(self, block_input)
            if attn_out is None:
                attn_out = self.linear_attn(hidden_states=block_input)
            if getattr(self.linear_attn, "_pov_pre", None) is not None:  # [pov-pre] never outlive a call
                self.linear_attn._pov_pre = None
        elif self.layer_type in _QSA_LAYER_TYPES:
            attn_out = None
            if ((_POV_PRE_QSA or _POV_SPLIT_QSA) and self._pov and injection is not None
                    and block_input.shape[0] >= _POV_MIN_TOKENS):
                # [pov-pre] / [pov-split]: projection from the previous tail, attention per part
                qkv = _POV_QSA_PRE.pop(self._pov_name, None)
                if qkv is not None and qkv.shape[0] != block_input.shape[0]:
                    qkv = None
                if qkv is not None or _POV_SPLIT_QSA:
                    attn_out = _pov_qsa_forward(self, block_input, positions, qkv)
            if attn_out is None:
                attn_out = self.self_attn(
                    hidden_states=block_input,
                    positions=positions,
                )
        else:
            raise ValueError("Invalid layer_type")

        if self._pov:
            if injection is not None:
                return torch.ops.vllm.qwen4_pov_tail(
                    hidden_states, attn_out, injection, self._pov_name
                )
            from vllm.distributed import tensor_model_parallel_all_reduce

            attn_out = tensor_model_parallel_all_reduce(attn_out)
            hidden_states, block_input, injection = (
                self.mlp_hyper_connection.combine_and_mix(
                    hidden_states, attn_out, injection
                )
            )
            mlp_out = self.mlp(block_input)
            if self._pov_moe_partial:
                mlp_out = tensor_model_parallel_all_reduce(mlp_out)
            return hidden_states, mlp_out, injection

        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel:
            attn_out = sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if self.use_sequence_parallel:
            # MoE consumes local tokens and returns complete local outputs.
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                # Only sum partial outputs. Reduced outputs already include all ranks.
                mlp_out = (
                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, (Qwen4ExpSparseMoeBlock, Qwen4ExpMegaMoeBlock)
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class Qwen4ExpModel(nn.Module, EagleModelMixin):  # [t2w-dflash-taps]
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type in _QSA_LAYER_TYPES
            and getattr(config, "indexer_n_heads", None) is not None
        )
        # Reserved for all QSA layers to reuse; on the model, not a local, so
        # the MTP proposer shares it with the draft.
        self.topk_indices_buffer: torch.Tensor | None
        if self._qsa_layer_ids:
            self.topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_qsa_topk_buffer_width(config),
                dtype=torch.int32,
            )
        else:
            self.topk_indices_buffer = None
        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        if _POV_PIPE:  # [pov-pipe] next-layer links; never into a PLE layer (it materializes first)
            seq = list(self.layers[self.start_layer : self.end_layer])
            for cur, nxt in zip(seq, seq[1:]):
                if getattr(cur, "_pov", False) and getattr(nxt, "_pov", False) and nxt.ple is None:
                    _POV_NEXT[cur._pov_name] = nxt
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def process_weights_after_loading(self) -> None:
        buffers = (self.topk_indices_buffer, self._mtp_hidden_buffer)
        if all(buffer is None or not buffer.is_meta for buffer in buffers):
            return
        # A PP stage may have no resident weights. Pinned PLE tables live on CPU.
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            return
        for buffer in buffers:
            if buffer is not None and buffer.is_meta:
                torch.utils.swap_tensors(
                    buffer, torch.empty_like(buffer, device=device)
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @staticmethod
    def _start_layer_ple_prefetch(
        layer: nn.Module,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> None:
        """Start a layer's PLE prefetch when the required inputs exist."""
        ple: Qwen4ExpPLELayer | None = getattr(layer, "ple", None)
        if ple is None:
            return
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        ple.start_prefetch(input_ids, query_start_loc, ngram_context)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        early = None
        if (
            _POV_EARLY_PLE and positions.shape[-1] >= _POV_MIN_TOKENS and input_ids is not None
            and query_start_loc is not None and ngram_context is not None and not self.use_hc_sequence_parallel
            and self.end_layer - self.start_layer > 1 and not torch.cuda.is_current_stream_capturing()
        ):
            early = self.layers[self.start_layer + 1]
            emb = None if early.ple is None else early.ple.ple_embedding.ngram_embedding
            if emb is None or not emb.supports_prefetch or not hasattr(emb, "_prefetch_buffer"):
                early = None
            else:
                self._start_layer_ple_prefetch(early, input_ids, query_start_loc, ngram_context)
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = sp_shard(hidden_states)
            # Expand only the local token rows when SP is enabled. cat hits a
            # vectorized copy path; repeat lowers to a slow broadcast copy.
            hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
            if early is not None:
                _ple_early_reduce(early.ple.ple_embedding.ngram_embedding, input_ids.reshape(-1).shape[0])
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        if self.start_layer < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[self.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )
        aux_hidden_states: list[torch.Tensor] = []  # [t2w-dflash-taps]
        # [pov-pipe] deepstack adds to the materialized streams after a layer, so it stays unpipelined
        _POV_CARRY.clear()
        _POV_ATTN.clear()
        _POV_SP.clear()
        _POV_SP_JOBS.clear()
        _POV_QSA_PRE.clear()
        _POV_STATE["active"] = _POV_PIPE and deepstack_input_embeds is None
        _POV_FINAL["x"] = None
        _POV_FINAL["mixer"] = (
            self.hyper_connection_mixer
            if _POV_FINALMIX and self._mtp_hidden_buffer is None and deepstack_input_embeds is None
            and type(self.hyper_connection_mixer).__name__ == "GatedResidual"
            else None
        )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer and self.layers[layer_idx + 1] is not early:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                aux_out=(  # [t2w-dflash-taps]
                    aux_hidden_states
                    if layer_idx in self.aux_hidden_state_layers
                    else None
                ),
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        if _POV_FINAL["x"] is not None:  # [pfcfg] the last layer's tail mixed it already, row-sharded
            multi_hidden, sample_hidden_states = None, _POV_FINAL["x"]
            _POV_FINAL["x"] = None
        else:
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                # Gather LM-head and MTP states together when both are needed.
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:  # [t2w-dflash-taps]
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
    SupportsEagle3,  # [t2w-dflash-taps]
):
    # The QSA indexer is not listed: quant configs read this mapping before the
    # model is built, and `Qwen4ExpQSAAttention` fuses `indexer.index_qk_proj`
    # into `qkv_proj` only when it is quantized like q/k/v.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        if self.model_config.dtype == torch.bfloat16:
            # Precompile the fused HC down+SiLU kernels for every CUDA-graph
            # capture size in the fused dispatch range, so no CuTe-DSL JIT
            # happens during graph capture.
            request_hc_down_silu_warmup(
                vllm_config.compilation_config.cudagraph_capture_sizes or (),
                self.config.hc_lowrank,
                self.config.hc_count,
                self.config.hidden_size * self.config.hc_count,
            )

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
            vllm_config.cache_config.use_replayssm,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        cache_config = vllm_config.cache_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
            cache_config.replayssm_buffer_len if cache_config.use_replayssm else None,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self._screen_logits(hidden_states) if _HEADSCREEN else None  # [headscreen]
        if logits is None:
            logits = self._lmpipe_logits(hidden_states)
        if logits is not None:
            return logits
        return self.logits_processor(self.lm_head, hidden_states)

    # [headscreen] QWEN4_HEADSCREEN=1 (headscreen overlay env, 0 = off): an int8 copy of the target lm_head and a proven
    # error bound find the tokens that can be among the best ones, only those are scored from the bf16 rows, and the returned
    # logits are -inf elsewhere. Used only while every request of the batch is covered (headscreen.py: _covered_k).
    def _screen_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        hs = self.__dict__.get("_headscreen")
        if hs is None:
            sys.path.insert(0, "/headscreen")
            from headscreen import Head

            lp, head = self.logits_processor, self.lm_head
            assert (type(lp).forward is LogitsProcessor.forward and lp.soft_cap is None and lp.scale == 1.0
                    and not lp.logits_as_input and getattr(head, "bias", None) is None
                    and type(head.quant_method).__name__ in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"))
            hs = self.__dict__["_headscreen"] = Head(head.weight, lp.org_vocab_size)
            logger.warning("headscreen: int8 copy of %s, %.0f MiB", tuple(head.weight.shape), hs.screen.bytes() / 2**20)
        return hs.logits(hidden_states)

    # [lmpipe] QWEN4_LMHEAD_PIPE="rows+rows+.../rows+..." (pov env, empty = off): the target lm_head as a few vocabulary
    # slices (each plan adds up to the shard's rows; the first plan is for <= 4 logit rows, the last for more) whose TP2
    # all-gather overlaps the next slice (cear.head_gather). Same weights, same full logits on both ranks; only the GEMM
    # split differs, so every sampling feature works as before.
    def _lmpipe_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if not _LMHEAD_PIPE:
            return None
        lp, head = self.logits_processor, self.lm_head
        ce = self.__dict__.get("_lmpipe_ce", 0)
        if ce == 0:
            from vllm.distributed.parallel_state import get_tp_group

            ce = getattr(get_tp_group().device_communicator, "ce_ar", None)
            ok = (ce is not None and hasattr(ce, "head_gather") and type(lp).forward is LogitsProcessor.forward
                  and lp.soft_cap is None and lp.scale == 1.0 and not lp.logits_as_input
                  and all(sum(p) == head.weight.shape[0] for p in _LMHEAD_PIPE)
                  and lp.head_dtype in (None, head.weight.dtype) and getattr(head, "bias", None) is None
                  and type(head.quant_method).__name__ in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"))
            ce = ce if ok else None
            logger.warning("lmpipe: lm_head all-gather pipeline %s (slices %s, head %s, %s)", "on" if ok else "OFF",
                           _LMHEAD_PIPE, tuple(head.weight.shape), type(head.quant_method).__name__)
            self.__dict__["_lmpipe_ce"] = ce
        if ce is None:
            return None
        logits = ce.head_gather(hidden_states, head.weight, _LMHEAD_PIPE[0 if hidden_states.shape[0] <= 4 else -1])
        return None if logits is None else logits[..., : lp.org_vocab_size]

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    SupportsHCSP,
    Qwen4ExpMixtureOfExperts,
    SupportsReplaySSM,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "qkv_proj": Qwen4ExpForCausalLM.packed_modules_mapping["qkv_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = ()
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def process_weights_after_loading(self) -> None:
        if self.use_deepstack and self.deepstack_input_embeds[0].is_meta:
            self.deepstack_input_embeds = [
                torch.zeros_like(embed, device=self.visual.device)
                for embed in self.deepstack_input_embeds
            ]

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> MambaStateShapes:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
