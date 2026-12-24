# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 Flash FP16 text implementation for local SM70 TP4.

This is an independent forward. V4's compression ratios, HC head and immediate
pre-mix are not compatible. The initial implementation deliberately admits
one request and at most 16K total tokens, with prefix caching disabled.
"""

import contextlib
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

import vllm.envs as envs
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.kernels.deepseek_v41_compression import V41C2State
from vllm.model_executor.kernels.mhc.deepseek_v41 import (
    collapse_hc,
    expand_hc,
    fp32_projection,
    hc_mixes,
)
from vllm.model_executor.kernels.mhc.deepseek_v41_fused import hc_transition
from vllm.model_executor.kernels.mhc.deepseek_v41_router import route_topk
from vllm.model_executor.layers.deepseek_v41_engram import (
    V41EngramHashState,
    apply_engram_gate,
)
from vllm.model_executor.layers.deepseek_v41_engram_io import (
    HandedEngram,
    SharedEngramIO,
)
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    maybe_prefix,
)
from vllm.models.deepseek_v41 import dense_tm, prompt_cache
from vllm.models.deepseek_v41.activations import swiglu
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.v41_multi_seq import (
    MAX_SLOTS,
    multi_seq_decision,
    multi_seq_requested,
)

from . import group_step, multi_rows, prefill_skip, six_rows
from .attention_ops import (
    WINDOW_RING,
    attend_paged_latents,
    gather_index_keys,
    insert_latents,
    insert_packed_rows,
    insert_window_ring,
    select_compressed_positions,
    select_packed_positions,
)
from . import prepare_side
from .attn_fuse import FUSE_ATTN_POST, FUSE_ATTN_PREP, attn_post, attn_prep
from .cache import V41LatentCache
from .contract import (
    ENGRAM_ROW_WORDS,
    INDEX_KEY_WIDTH,
    KV_ROW_WIDTH,
    MID_PREFILL_SKIP_KNOB,
    StagePlan,
    check_mid_prefill_skip,
    mid_prefill_skip_requested,
    prefill_skip_stage,
    stage_keeps_weight,
    stage_plans,
    validate_runtime_geometry,
)
from .engram_gather import gather_and_gate
from .expert_topp import active_rule, route_hook
from .norm import short_rms_max_rows, short_rms_norm
from .parts import Parts, Progress, count_pieces, run_to_end
from .pp_commit import StageCommit
from .prefill_scratch import reuse_attention_output
from .quant_rope import apply_rope, attention_qdq, rope_table
from .run_ahead import HandedTensors
from .start_side import DECODE_ROWS, StartSide
from .step_rope import STEP_ROWS, StepRope, turn
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41_rows_exchange import RowsExchange

logger = init_logger(__name__)

_PUSH_HC6 = envs.VLLM_V41_PUSH_HC6
# Snapshot the settings of this worker at graph capture. The prompt controls
# apply outside the six-row graph. Dispatch markers identify eligible layers.
_K23_GRAPH_SETTINGS = " ".join(
    f"{name}=1"
    for name in (
        "VLLM_V41_ENGRAM_DMA",
        "VLLM_V41_ENGRAM_UNPACK",
        "VLLM_V41_EXPERT_W2_K80",
        "VLLM_V41_INDEX_ROWS",
        "VLLM_V41_PREP_SIDE6",
        "VLLM_V41_SCORE_PUSH6",
        "VLLM_V41_TILE_KV6",
        "VLLM_V41_PUSH_HC6",
        "VLLM_V41_RETRY_QKV6",
        "VLLM_V41_RETRY_GATE6",
    )
    if getattr(envs, name)
)
_HC_ROWS = envs.VLLM_V41_HC_ROWS
# The rows of _HC_ROWS from the first mix of a stage to its hand-off, through
# both Engrams of the first stage (needs _HC_ROWS).
_EDGE_ROWS = envs.VLLM_V41_EDGE_ROWS
if _EDGE_ROWS and not _HC_ROWS:
    raise ValueError("VLLM_V41_EDGE_ROWS=1 requires VLLM_V41_HC_ROWS=1")
# The same split, and the weights PROMPT_CACHE keeps ready, on the chunks a
# stage stops early on (after layer 20's attention). Without it such a chunk
# runs every row of layers 14 to 19 on all four cards.
_SKIP_SPLIT = envs.VLLM_V41_SKIP_SPLIT
if _SKIP_SPLIT and not _EDGE_ROWS:
    raise ValueError("VLLM_V41_SKIP_SPLIT=1 requires VLLM_V41_EDGE_ROWS=1")
# On such a chunk nothing reads the output of the attention it stops after: only
# the rows, keys and window it stores. The switch leaves the rest of it out.
_SKIP_KEYS = envs.VLLM_V41_SKIP_KEYS


def _round_as(text: str) -> frozenset[int] | None:
    """VLLM_V41_PP_ROUND_AS: "14,28" for answers first given by stages that
    begin at layers 0, 14 and 28; None when it is not set."""
    if not text:
        return None
    firsts = [int(item) for item in text.split(",")]
    if firsts != sorted(set(firsts)) or not 0 < firsts[0] <= firsts[-1] < 40:
        raise ValueError(f"VLLM_V41_PP_ROUND_AS={text!r}: ascending first layers of later stages")
    return frozenset(firsts)


# Between two layers of one stage one fused kernel adds up the residual, the
# next layer's mixes and its input. Where a stage ends the sender runs an
# expand kernel and the receiver a mix and a collapse kernel, which add in
# another order. A cut at a layer that is not named here lay inside a stage
# when the accepted answers were given, so both sides run the fused kernel.
_ROUND_AS = _round_as(envs.VLLM_V41_PP_ROUND_AS)
# v41_pp_handoff.SWITCH (not imported: it imports this package's stage plan).
_LEAN_HANDOFF = os.environ.get("VLLM_V41_PP_LEAN_HANDOFF") == "1"
_ROWS_EXCHANGE = envs.VLLM_V41_ROWS_EXCHANGE != "0"
_GATE_ROWS = envs.VLLM_V41_GATE_ROWS
_QKV_ROWS = envs.VLLM_V41_QKV_ROWS
_C2_ROWS = envs.VLLM_V41_C2_ROWS
_STEP_ROPE = envs.VLLM_V41_STEP_ROPE
_NORM_ROWS = envs.VLLM_V41_NORM_ROWS
_FFN_SUM = envs.VLLM_V41_FFN_SUM
# The prompt switches that say nothing of their own. Each worker names the ones
# that are on, so that a boot's log shows what every worker runs.
_PROMPT_SWITCHES = {
    name: value
    for name, value in (
        ("VLLM_V41_EDGE_ROWS", _EDGE_ROWS),
        ("VLLM_V41_HOST_ROWS", envs.VLLM_V41_HOST_ROWS),
        ("VLLM_V41_STEP_ROPE", _STEP_ROPE),
        ("VLLM_V41_NORM_ROWS", _NORM_ROWS),
        ("VLLM_V41_FFN_SUM", _FFN_SUM),
        ("VLLM_V41_HC_FOLD", envs.VLLM_V41_HC_FOLD),
        ("VLLM_V41_PROMPT_CACHE", int(prompt_cache.MODE.value)),
        ("VLLM_V41_SKIP_SPLIT", _SKIP_SPLIT),
        ("VLLM_V41_SKIP_KEYS", _SKIP_KEYS),
    )
    if value
}
_HC_FUSED = envs.VLLM_V41_HC_FUSED == "1"
if _SKIP_KEYS and not _HC_FUSED:
    raise ValueError("VLLM_V41_SKIP_KEYS=1 requires VLLM_V41_HC_FUSED=1")
_ROUTER_FUSED = envs.VLLM_V41_ROUTER_FUSED == "1"
_ENGRAM_GATHER_ROWS = int(envs.VLLM_V41_ENGRAM_GATHER_ROWS)
_PREFILL_SCRATCH_REUSE = envs.VLLM_V41_PREFILL_SCRATCH_REUSE == "1"
if _ENGRAM_GATHER_ROWS < 0:
    raise ValueError("VLLM_V41_ENGRAM_GATHER_ROWS must be nonnegative")


class V41Norm(nn.Module):
    def __init__(self, size, eps=1e-20):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(size, dtype=torch.float32), requires_grad=False
        )
        self.eps = eps

    def forward(self, x):
        if (
            x.is_cuda
            and x.dtype == torch.float16
            and x.ndim == 2
            and 1 <= x.shape[0] <= short_rms_max_rows()
            and x.shape[1] in (128, 512, 1280, 5120)
            and x.is_contiguous()
        ):
            return short_rms_norm(x, self.weight, self.eps)
        values = x.float()
        return (
            values
            * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
            * self.weight
        ).to(x.dtype)


class V41SharedMLP(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        h, intermediate = config.hidden_size, config.moe_intermediate_size
        kwargs = dict(bias=False, return_bias=False, quant_config=quant_config)
        self.gate_proj = ColumnParallelLinear(
            h, intermediate, prefix=prefix + ".gate_proj", **kwargs
        )
        self.up_proj = ColumnParallelLinear(
            h, intermediate, prefix=prefix + ".up_proj", **kwargs
        )
        self.down_proj = RowParallelLinear(
            intermediate,
            h,
            reduce_results=False,
            prefix=prefix + ".down_proj",
            **kwargs,
        )

    def forward(self, x):
        pair = dense_tm.fused(self.gate_proj, x)
        if pair is None:
            pair = prompt_cache.shared_pair(x, self.gate_proj, self.up_proj)
        gate, up = pair if pair is not None else (self.gate_proj(x), self.up_proj(x))
        activated = swiglu(gate, up)
        return self.down_proj(activated)


def _sums_through_nccl(x: torch.Tensor) -> bool:
    """A prompt chunk whose expert output is added on this card and then summed
    by NCCL. Smaller ones have the engine's own sum of both parts at once."""
    if not (
        x.ndim == 2
        and 64 <= x.shape[0] <= 4096
        and x.shape[1] == 5120
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and get_tensor_model_parallel_world_size() == 4
    ):
        return False
    from vllm.distributed import get_tp_group

    small = get_tp_group().device_communicator.ca_comm
    return small is None or not small.should_custom_ar(x)


def _full_prompt(x: torch.Tensor) -> bool:
    return (
        x.shape == (4092, 5120)
        and x.is_cuda
        and x.dtype == torch.float16
        and get_tensor_model_parallel_world_size() == 4
    )


def _attention_projections(
    x: torch.Tensor, query: ReplicatedLinear, window: ReplicatedLinear
) -> tuple[torch.Tensor, torch.Tensor]:
    if _QKV_ROWS and _full_prompt(x):
        rows = _PrefillRows.split(len(x))
        local = x[rows.part]
        return rows.gather(query(local)), rows.gather(window(local))
    return query(x), window(x)


def _gate_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        _GATE_ROWS
        and weight.shape == (384, 5120)
        and weight.dtype == torch.bfloat16
        and _full_prompt(x)
    ):
        rows = _PrefillRows.split(len(x))
        return rows.gather(fp32_projection(x[rows.part], weight))
    return fp32_projection(x, weight)


_Mix = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _expand_as_inside(
    y: torch.Tensor, hidden: torch.Tensor, mix: _Mix, norm: torch.Tensor
) -> None:
    """The sender's half of a cut that rounds as inside a stage: expand_hc in
    place by the fused kernel. The next layer's input it also makes is dropped."""
    pre, post, comb = mix
    hc_transition(hidden, y, post, comb, pre, norm)


def _mix_as_inside(
    hidden: torch.Tensor,
    pre: torch.Tensor,
    norm: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
) -> tuple[torch.Tensor, _Mix]:
    """The receiver's half: the fused kernel on a residual that is expanded
    already. With 1 on the diagonal of comb, 0 elsewhere and post 0 its expand
    returns every value it was given (a zero may change its sign)."""
    rows, streams, width = hidden.shape
    comb = hidden.new_zeros((rows, streams, streams))
    comb.diagonal(dim1=1, dim2=2).fill_(1)
    return hc_transition(
        hidden,
        hidden.new_zeros((rows, width), dtype=torch.float16),
        hidden.new_zeros((rows, streams)),
        comb, pre, norm, fn, scale, base,
    )


@dataclass(frozen=True)
class _PrefillRows:
    """The full-width attention and FFN sums are unchanged.

    Only this rank's rows of the residual are current until finish(). The
    collapsed half inputs alone are gathered between sublayers.
    """

    tokens: int
    width: int
    part: slice

    @classmethod
    def split(cls, tokens: int) -> "_PrefillRows":
        width = (tokens + 3) // 4
        first = get_tensor_model_parallel_rank() * width
        return cls(tokens, width, slice(first, min(first + width, tokens)))

    @classmethod
    def for_stage(cls, start: int, end: int, tokens: int) -> "_PrefillRows | None":
        if (
            _HC_ROWS
            and 768 <= tokens <= 4092
            and (start, end)
            in (
                *((0, 14), (14, 28), (28, 40)),
                *((0, 8), (8, 14), (28, 36), (36, 40)),  # a test layout, not released
            )
            and envs.VLLM_V41_MHC_PREFILL == "1"
            and not _PP_BOUNDARY_SIM
            and get_tensor_model_parallel_world_size() == 4
        ):
            return cls.split(tokens)
        return None

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        exchange = _rows_exchange()
        if exchange is not None and exchange.carries(local, self.tokens):
            return exchange.gather(local, self.tokens, self._gather)
        return self._gather(local)

    def _gather(self, local: torch.Tensor) -> torch.Tensor:
        # Only the last rank can be short. Pad the transfer, never the model.
        if len(local) != self.width:
            local = torch.cat((local, local[: self.width - len(local)]))
        full = tensor_model_parallel_all_gather(local, dim=0)
        return full if len(full) == self.tokens else full[: self.tokens]

    def auxiliary(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.gather(hidden[self.part].mean(1).mul_(2.0**-6).half())

    # -- VLLM_V41_EDGE_ROWS: the parts of a stage that still ran every row on
    # every rank (first mix, both Engrams, the gather before the hand-off).
    def open(self, embedded: torch.Tensor) -> torch.Tensor:
        """The four FP32 streams of this rank's rows; the rest stays unset."""
        streams = torch.empty(
            (self.tokens, 4, embedded.shape[-1]),
            dtype=torch.float32, device=embedded.device,
        )
        streams[self.part].copy_(embedded[self.part][:, None])
        return streams

    def first_mix(
        self,
        hidden: torch.Tensor,
        pre: torch.Tensor,
        norm: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, _Mix]:
        """hc_mixes and collapse_hc, where no transition made the inputs."""
        local = hidden[self.part]
        if len(pre) == self.tokens:
            pre = pre[self.part]
        mix = hc_mixes(hidden, fn, scale, base, part=self.part)
        return self.gather(collapse_hc(local, pre, norm)), mix

    def first_mix_as_inside(
        self,
        hidden: torch.Tensor,
        pre: torch.Tensor,
        norm: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, _Mix]:
        if len(pre) == self.tokens:
            pre = pre[self.part]
        out, mix = _mix_as_inside(hidden[self.part], pre, norm, fn, scale, base)
        return self.gather(out), mix

    def close_as_inside(
        self, y: torch.Tensor, hidden: torch.Tensor, mix: _Mix, norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _expand_as_inside(y[self.part], hidden[self.part], mix, norm)
        return hidden, self.gather(mix[0])

    def expand(self, y: torch.Tensor, hidden: torch.Tensor, mix: _Mix) -> None:
        _, post, comb = mix
        expand_hc(y[self.part], hidden[self.part], post, comb, inplace=True)

    def exchange(self, local: torch.Tensor) -> torch.Tensor:
        """[tokens, C] of this rank's columns -> [own rows, 4 C] of every rank's."""
        from vllm.distributed import get_tp_group

        comm = get_tp_group().device_communicator.pynccl_comm
        if comm is None or comm.disabled or not local.is_contiguous():
            raise RuntimeError("V41_EDGE_ROWS requires PyNCCL and a contiguous projection")
        rank, columns = get_tensor_model_parallel_rank(), local.shape[1]
        own = self.part.stop - self.part.start
        parts = local.new_empty((4, own, columns))
        comm.group_start()
        for peer in range(4):
            if peer != rank:
                first = peer * self.width
                comm.send(local[first : min(first + self.width, self.tokens)], peer)
                comm.recv(parts[peer], peer)
        comm.group_end()
        parts[rank].copy_(local[self.part])
        return parts.transpose(0, 1).reshape(own, 4 * columns)

    def close(
        self, y: torch.Tensor, hidden: torch.Tensor, mix: _Mix
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """finish() without the gather of the residual."""
        self.expand(y, hidden, mix)
        return hidden, self.gather(mix[0])

    def complete(self, hidden: torch.Tensor) -> torch.Tensor:
        """The hand-off sends each rank's own quarter. Where a quarter of the
        tensor is a whole number of rows it is this rank's part already."""
        if self.tokens == 4 * self.width and _LEAN_HANDOFF:
            return hidden
        return self.gather(hidden[self.part].contiguous())

    def last(
        self, hidden: torch.Tensor, y: torch.Tensor, mix: _Mix, norm: torch.Tensor
    ) -> torch.Tensor:
        pre, post, comb = mix
        result, _ = hc_transition(
            hidden[self.part], y[self.part], post, comb, pre, norm
        )
        return self.gather(result)

    def transition(
        self,
        hidden: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        norm: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, _Mix]:
        part = self.part
        if len(pre) == len(hidden):  # first mix after the Engram
            post, comb, pre = post[part], comb[part], pre[part]
        out, mix = hc_transition(
            hidden[part], y[part], post, comb, pre, norm, fn, scale, base
        )
        return self.gather(out), mix

    def finish(
        self, y: torch.Tensor, hidden: torch.Tensor, mix: _Mix
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.distributed import get_tp_group

        # NCCL in-place AllGather requires the local input at rank * count.
        # Use the original allocation, avoiding a second 320 MiB residual.
        comm = get_tp_group().device_communicator.pynccl_comm
        if comm is None or comm.disabled or not hidden.is_contiguous():
            raise RuntimeError("V41_HC_ROWS requires PyNCCL and a contiguous residual")
        pre, post, comb = mix
        local = hidden[self.part]
        expand_hc(y[self.part], local, post, comb, inplace=True)
        if self.tokens == 4 * self.width:
            comm.all_gather(hidden, local)
        else:
            hidden = self.gather(local)
        return hidden, self.gather(pre)


def _rows_exchange() -> "RowsExchange | None":
    """VLLM_V41_ROWS_EXCHANGE: this board's exchange, None with the switch off."""
    if not _ROWS_EXCHANGE:
        return None
    from vllm.distributed import get_tp_group

    exchange = get_tp_group().device_communicator.rows_exchange
    if exchange is None:
        raise RuntimeError("VLLM_V41_ROWS_EXCHANGE has no exchange on this board")
    return exchange


class V41Gate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(
                config.n_routed_experts, config.hidden_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.temperature = getattr(config, "gate_temp", 1.0)
        if envs.VLLM_V41_SLIM_ROUTE6:
            from vllm.model_executor.kernels import v41slimr_bind

            v41slimr_bind.prepare()  # what it needs, and a missing or changed library, stop the boot

    def forward(self, x):
        logits = _gate_projection(x, self.weight)
        return logits if self.temperature == 1.0 else logits / self.temperature


class V41MoE(nn.Module):
    # Target layers take the lossy decode prune (VLLM_V41_PRUNE_*); drafts do not.
    prune_routes = True
    live = None  # live_rows.bind sets it on the target's layers
    routed = None  # six_rows.partials: around one call, the experts its own router chose

    def __init__(self, vllm_config, prefix):
        super().__init__()
        c = vllm_config.model_config.hf_text_config
        self.gate = V41Gate(c)
        self.shared_experts = V41SharedMLP(
            c, vllm_config.quant_config, prefix + ".shared_experts"
        )
        self.scale = c.routed_scaling_factor
        self.experts = FusedMoE(
            num_experts=c.n_routed_experts,
            top_k=c.num_experts_per_tok,
            hidden_size=c.hidden_size,
            intermediate_size=c.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=prefix + ".experts",
            custom_routing_function=self._route,
            shared_experts=self.shared_experts,
            swiglu_limit=10.0,
            router_logits_dtype=torch.float32,
        )
        self.experts.expert_mapping = FusedMoE.make_expert_params_mapping(
            self, "gate_proj", "down_proj", "up_proj", c.n_routed_experts
        )

    def _route(self, hidden_states, gating_output, topk, renormalize):
        del hidden_states, renormalize
        if self.routed is not None:
            return self.routed.weights, self.routed.experts
        if _ROUTER_FUSED and gating_output.is_cuda:
            # The lossy decode prune runs inside the router kernel (no launch).
            rule = active_rule(self, gating_output.shape[0])
            if rule is not None and _PRED_STATS:
                raise RuntimeError("VLLM_V41_PRUNE_* excludes VLLM_V41_PRED_STATS")
            routed = route_topk(
                gating_output.float(), self.gate.bias, topk, self.scale, prune=rule,
                live=self.live,
            )
            if _SKIP_SUBST:
                stash_router(gating_output.float(), self.gate.bias, self.scale)
            if _PRED_STATS and getattr(self, "_v41_index", None) is not None:
                _score_prediction(self._v41_index, routed[1])
            return routed
        scores = F.softplus(gating_output).sqrt()
        indices = (scores + self.gate.bias).topk(topk, dim=-1).indices
        probabilities = scores.gather(1, indices)
        probabilities = probabilities / (probabilities.sum(-1, keepdim=True) + 1e-20)
        return route_hook(
            self, (probabilities * self.scale).contiguous(), indices, self.scale
        )

    def forward(self, x):
        # A drafter layer routes to three experts and never sees a prompt here.
        if _FFN_SUM and self.experts.top_k == 6 and _sums_through_nccl(x):
            return self._prompt(x)
        return self.experts(hidden_states=x, router_logits=self.gate(x))

    def _prompt(self, x):
        """VLLM_V41_FFN_SUM: the runner's steps on a prompt chunk, in its order,
        except that the routed sum adds the shared expert's output itself."""
        native = self.experts.quant_method.native_moe
        if native is None:
            raise RuntimeError("VLLM_V41_FFN_SUM needs the native NVFP4 experts")
        logits = self.gate(x)
        shared = self.shared_experts(x)
        weights, ids = self._route(x, logits, self.experts.top_k, True)
        partial = native.forward_prefill(
            x, ids.to(torch.int32).contiguous(), weights.contiguous(), shared=shared
        )
        return tensor_model_parallel_all_reduce(partial)


class V41Engram(nn.Module):
    def __init__(self, config, quant_config, layer, prefix):
        super().__init__()
        self.channel = tuple(config.engram_layer_ids).index(layer)
        self.wkv = ColumnParallelLinear(
            6144,
            5 * config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=prefix + ".wkv",
        )
        self.q_weight = nn.Parameter(
            torch.empty(4, config.hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.k_weight = nn.Parameter(
            torch.empty(4, config.hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x, io, valid_tokens, rows: "_PrefillRows | None" = None):
        embedding = io.runtime.lookup(self.channel, x.shape[0])
        if rows is not None:
            apply_engram_gate(
                x[rows.part], rows.exchange(self.wkv(embedding)),
                self.q_weight, self.k_weight, valid_tokens[rows.part], inplace=True,
            )
            return x
        return gather_and_gate(
            self.wkv(embedding), x, self.q_weight, self.k_weight,
            valid_tokens, _ENGRAM_GATHER_ROWS,
        )


class V41TailEngram(nn.Module):
    """What a stage holds at ``layers[L]`` when it applies layer L's Engram
    at its end (contract.StagePlan.tail_engram) and layer L itself runs on
    the next stage: that layer's Engram under its checkpoint name
    (``layers.L.engram``), and nothing else of the layer."""

    def __init__(self, config, quant_config, layer, prefix):
        super().__init__()
        self.engram = V41Engram(config, quant_config, layer, prefix + ".engram")


class V41Compressor(nn.Module):
    def __init__(self, c, quant_config, ratio, prefix):
        super().__init__()
        self.ratio = ratio
        dtype = torch.float32 if ratio == 2 else torch.float16
        kwargs = dict(
            bias=False, return_bias=False, quant_config=quant_config, params_dtype=dtype
        )
        self.wkv = ReplicatedLinear(
            c.hidden_size, 512, prefix=prefix + ".wkv", **kwargs
        )
        self.norm = V41Norm(512)
        self.cache = (
            None if _PACKED_KV else V41LatentCache(prefix + ".cache", ratio=ratio)
        )
        if ratio == 2:
            self.wgate = ReplicatedLinear(
                c.hidden_size, 512, prefix=prefix + ".wgate", **kwargs
            )
            self.state = V41C2State(self.norm.weight)

    def _c2_projections(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Pool and commit only after both FP32 operands have their original
        # order. A 1,023-row boundary can split a pair across two ranks.
        if _C2_ROWS and _full_prompt(x):
            rows = _PrefillRows.split(len(x))
            local = x[rows.part].float()
            return rows.gather(self.wkv(local)), rows.gather(self.wgate(local))
        return self.wkv(x.float()), self.wgate(x.float())

    def forward(self, x, positions, profile=False):
        if self.ratio == 1:
            return self.norm(self.wkv(x))
        values, scores = self._c2_projections(x)
        if profile:
            return self.norm(values.half())
        return self.state(values, scores, positions)[0]


class V41Indexer(nn.Module):
    def __init__(self, c, quant_config, source, ratio, prefix):
        super().__init__()
        kwargs = dict(bias=False, return_bias=False, quant_config=quant_config)
        self.wq_b = ColumnParallelLinear(
            c.q_lora_rank,
            c.index_n_heads * c.index_head_dim,
            prefix=prefix + ".wq_b",
            **kwargs,
        )
        self.weights_proj = ColumnParallelLinear(
            c.hidden_size, c.index_n_heads, prefix=prefix + ".weights_proj", **kwargs
        )
        self.heads = c.index_n_heads // 4
        if source:
            self.wk = ReplicatedLinear(512, 128, prefix=prefix + ".wk", **kwargs)
            self.k_norm = V41Norm(128)
            self.k_cache = (
                None
                if _PACKED_KV
                else V41LatentCache(prefix + ".k_cache", head_dim=128, ratio=ratio)
            )

    def prepare_keys(
        self, latent, positions, valid_tokens, table, ratio, store=None, layer=None
    ):
        key = self.k_norm(self.wk(latent))
        group_positions = positions - (ratio - 1)
        # Incomplete groups are never inserted; clamp their unused position
        # before the rotation so a first C2 token cannot index row -1.
        key = apply_rope(key, group_positions.clamp_min(0), table)
        if store is not None:
            # Packed FP4 rows reproduce the QDQ values exactly.
            insert_packed_rows(
                store.index[layer],
                key,
                positions,
                valid_tokens,
                ratio=ratio,
                compressed=False,
            )
            # The FP16 key the packed row was made from: a stage that mirrors
            # this source packs the same values (contract.StagePlan).
            return key
        key = attention_qdq(key, fp4=True, group=32)
        metadata = self.k_cache.metadata()  # type: ignore[union-attr]
        insert_latents(
            self.k_cache.kv_cache,  # type: ignore[union-attr]
            key,
            positions,
            valid_tokens,
            metadata.block_table,
            block_size=metadata.block_size,
            ratio=ratio,
        )

    def forward(
        self,
        x,
        qr,
        positions,
        valid_tokens,
        table,
        source_cache,
        ratio,
        store=None,
        source=None,
        angles=None,
    ):
        query = self.wq_b(qr).view(x.shape[0], self.heads, 128)
        if angles is not None:
            query = attention_qdq(turn(query, angles), fp4=True, group=32)
        else:
            query = attention_qdq(
                apply_rope(query, positions, table), fp4=True, group=32
            )
        weights = self.weights_proj(x) * (1.0 / 64.0)
        if store is not None:
            return select_packed_positions(
                query,
                weights,
                store.index[source],
                positions,
                valid_tokens,
                ratio,
                tensor_model_parallel_all_reduce,
                bank=getattr(store, "index_bank", None),
            )
        metadata = source_cache.metadata()
        keys = gather_index_keys(
            source_cache.kv_cache,
            metadata.block_table,
            positions,
            valid_tokens,
            block_size=metadata.block_size,
            ratio=ratio,
        )
        return select_compressed_positions(
            query,
            weights,
            keys,
            positions,
            valid_tokens,
            ratio,
            tensor_model_parallel_all_reduce,
        )


# ---- debug: cross-layer expert prediction accuracy (VLLM_V41_PRED_STATS=1) ----
_PRED_STATS = envs.VLLM_V41_PRED_STATS == "1"
_PREFETCH_HINTS = envs.VLLM_V41_PREFETCH == "1"
from vllm.model_executor.layers.quantization.gguf_shared_runtime import (  # noqa: E402
    publish_prefetch_hints,
    stash_router,
)

_SKIP_SUBST = (
    float(envs.VLLM_V41_SKIP_BELOW) > 0
    and envs.VLLM_V41_SKIP_DEFER == "1"
    and (envs.VLLM_V41_SKIP_SUBST == "1" or envs.VLLM_V41_SKIP_RENORM == "1")
)
_PRED = {}
_PRED_KS = (6, 8, 12, 16)
_PRED_COUNT = {}


def _pred_counters(device):
    if "hit" not in _PRED_COUNT:
        # [lookahead 1..2, k] hits / predicted; [lookahead] actual totals
        _PRED_COUNT["hit"] = torch.zeros(2, len(_PRED_KS), device=device)
        _PRED_COUNT["pred"] = torch.zeros(2, len(_PRED_KS), device=device)
        _PRED_COUNT["actual"] = torch.zeros(2, device=device)
    return _PRED_COUNT


def _predict_next(layers, i, inputs):
    for d in (1, 2):
        j = i + d
        if j < len(layers):
            moe = layers[j].ffn
            logits = moe.gate(inputs).float()
            score = torch.nn.functional.softplus(logits).sqrt() + moe.gate.bias
            _PRED[(j, d)] = score.topk(max(_PRED_KS), dim=-1).indices


def _score_prediction(index, ids):
    c = _pred_counters(ids.device)
    actual = torch.zeros(384, device=ids.device).scatter_(0, ids.flatten().long(), 1.0)
    for d in (1, 2):
        pred = _PRED.get((index, d))
        if pred is None or pred.shape[0] != ids.shape[0]:
            continue
        c["actual"][d - 1] += actual.sum()
        for n, k in enumerate(_PRED_KS):
            p = torch.zeros(384, device=ids.device).scatter_(
                0, pred[:, :k].flatten(), 1.0
            )
            c["hit"][d - 1, n] += (p * actual).sum()
            c["pred"][d - 1, n] += p.sum()


def prediction_report():
    if "hit" not in _PRED_COUNT:
        return None
    hit, pred, act = (_PRED_COUNT[k].cpu().tolist() for k in ("hit", "pred", "actual"))
    out = {}
    for d in (0, 1):
        for n, k in enumerate(_PRED_KS):
            out[f"ahead{d + 1}_top{k}"] = dict(
                recall=round(hit[d][n] / max(1.0, act[d]), 3),
                precision=round(hit[d][n] / max(1.0, pred[d][n]), 3),
                predicted_per_layer_over_actual=round(pred[d][n] / max(1.0, act[d]), 2),
            )
    return out


def _join_expert_writebacks():
    from vllm.model_executor.layers.quantization import gguf_shared_runtime

    gguf_shared_runtime.join_writebacks()


class _SharedAttention:
    def __init__(self):
        self.prep_stream = (
            torch.cuda.Stream() if envs.VLLM_V41_PREP_SIDE6 else None
        )
        self.layers = {}
        self.topk = None
        # Padding-token mask of the current forward (same for every layer).
        self.valid = None
        # Layer 0's window metadata, shared by the window-ring layers.
        self.metadata = None
        # VLLM_V41_STEP_ROPE: this forward's rotation rows of both rope bases
        # (step_rope); None outside a forward that wrote them.
        self.angles: torch.Tensor | None = None
        # G4b packed KV store (None: paged FP16 caches).
        self.store = None
        # This forward's (compressed latents, index keys) of the KV source the
        # stage exports to the next one (contract.StagePlan.export_source).
        self.export = None

    def step_angles(self, compressed) -> torch.Tensor | None:
        """The rows by which a layer of that base turns this step's tokens."""
        return None if self.angles is None else self.angles[int(bool(compressed))]


_ATT_T = {
    "on": __import__("os").environ.get("VLLM_V41_ATTN_TIMING", "0") == "1",
    "marks": [],
}


def _tmark(name, tokens):
    if _ATT_T["on"] and tokens > 256:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        _ATT_T["marks"].append((name, e))


def _treport(tokens):
    marks = _ATT_T["marks"]
    _ATT_T["marks"] = []
    if not marks or get_tensor_model_parallel_rank() != 0:
        return
    torch.accelerator.synchronize()
    total: Any = {}
    for (a, ea), (_, eb) in zip(marks, marks[1:]):
        total[a] = total.get(a, 0.0) + ea.elapsed_time(eb)
    text = " ".join(
        f"{k}={v:.0f}" for k, v in sorted(total.items(), key=lambda kv: -kv[1])
    )
    print(f"[attn timing] tokens {tokens} ms: {text}", flush=True)


# G4b: packed FP4 KV (host compressed latents + GPU hot ring, GPU index keys).
_PACKED_KV = (envs.VLLM_V41_PACKED_KV or "0") == "1"
_EMPTY_CACHE_TOKENS = int(envs.VLLM_V41_EMPTY_CACHE_TOKENS)
_WINDOW_RINGS = envs.VLLM_V41_WINDOW_RING == "1"
# Reference for the PP2 bit-identity check (M1): one stage takes the pipeline
# boundary branch before this target layer. 0: off.
_PP_BOUNDARY_SIM = int(envs.VLLM_V41_PP_BOUNDARY_SIM or 0)
# VLLM_V41_PP_MID_PREFILL_SKIP=1 (unset or 0: off, the forward below is the one before the switch existed): a stage
# between the first and the last stops after the last KV source's attention on a prompt chunk the skip rule skips,
# as the last stage does (contract.prefill_skip_stage). A value other than 0 or 1 refuses at import.
_MID_PREFILL_SKIP = mid_prefill_skip_requested()


class V41Attention(nn.Module):
    ring_capable = True

    def __init__(self, c, quant_config, layer, shared, prefix):
        super().__init__()
        self.layer, self.shared = layer, shared
        self.ratio = c.compress_ratios[layer]
        self.heads, self.groups = c.num_attention_heads // 4, c.o_groups // 4
        self.rank = get_tensor_model_parallel_rank()
        kwargs = dict(bias=False, return_bias=False, quant_config=quant_config)
        self.wq_a = ReplicatedLinear(
            c.hidden_size, c.q_lora_rank, prefix=prefix + ".wq_a", **kwargs
        )
        self.q_norm = V41Norm(c.q_lora_rank)
        self.wq_b = ColumnParallelLinear(
            c.q_lora_rank,
            c.num_attention_heads * 512,
            prefix=prefix + ".wq_b",
            **kwargs,
        )
        self.wkv = ReplicatedLinear(
            c.hidden_size, 512, prefix=prefix + ".wkv", **kwargs
        )
        self.kv_norm = V41Norm(512)
        self.wo_a = ColumnParallelLinear(
            4096, c.o_groups * c.o_lora_rank, prefix=prefix + ".wo_a", **kwargs
        )
        self.wo_b = RowParallelLinear(
            c.o_groups * c.o_lora_rank, c.hidden_size, prefix=prefix + ".wo_b", **kwargs
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.heads, dtype=torch.float32), requires_grad=False
        )
        self.attn_sink.weight_loader = self._load_sink
        # The first layer of each pipeline stage keeps the paged window
        # cache: it anchors the per-step metadata (layer 0; layer 20 on the
        # second PP2 stage). Other target layers keep their window in a
        # private ring instead of a full-length KV-manager allocation (G4).
        # A simulated boundary layer keeps a paged cache too, as it would
        # as the first layer of the second stage.
        self.ring_window = (
            _WINDOW_RINGS
            and self.ring_capable
            and layer > v41_stage_bounds(c)[0]
            and layer != _PP_BOUNDARY_SIM
        )
        # A compressed anchor (layer 20 on the second PP2 stage, or the
        # simulated boundary) keeps its paged cache for the metadata, but
        # the packed attention path reads window keys only from a ring, so
        # it also keeps a ring, filled after every step like the others.
        self.anchor_ring = (
            _WINDOW_RINGS
            and self.ring_capable
            and not self.ring_window
            and layer > 0
            and bool(self.ratio)
        )
        if self.ring_window or self.anchor_ring:
            self.register_buffer(
                "window_ring",
                torch.zeros(
                    WINDOW_RING,
                    512,
                    dtype=torch.float16,
                    device=torch.device(
                        "cuda", torch.accelerator.current_device_index()
                    ),
                ),
                persistent=False,
            )
        if not self.ring_window:
            self.window_cache = V41LatentCache(
                prefix + ".window_cache", sliding_window=c.sliding_window + 6
            )
        self.source = max((i for i in c.kv_source_layer_ids if i <= layer), default=-1)
        owns_kv = layer in c.kv_source_layer_ids
        # A KV source the next pipeline stage mirrors hands its rows over.
        self.export_rows = owns_kv and layer == v41_stage_plan(c).export_source
        if owns_kv:
            self.compressor = V41Compressor(
                c, quant_config, self.ratio, prefix + ".compressor"
            )
            shared.layers[layer] = self
        if layer in c.index_source_layer_ids:
            self.indexer = V41Indexer(
                c, quant_config, owns_kv, self.ratio, prefix + ".indexer"
            )

    def _load_sink(self, parameter, loaded):
        parameter.data.copy_(
            loaded[self.rank * self.heads : (self.rank + 1) * self.heads]
        )

    def _window_projection(self, x):
        if envs.VLLM_V41_SPLIT_QKV6:
            split = six_rows.project(self.wq_a.v41_small_m, x, self.q_norm.weight, self.q_norm.eps)
            if split is not None:
                return split
        pair = dense_tm.fused(self.wq_a, x)
        if pair is not None:
            q_low, kv_low = pair
        elif _QKV_ROWS and self.ring_capable:
            q_low, kv_low = _attention_projections(x, self.wq_a, self.wkv)
        else:
            q_low, kv_low = self.wq_a(x), self.wkv(x)
        return self.q_norm(q_low), kv_low

    def _window_rows(self, x, positions, table, *, window_only=False):
        """VLLM_V41_NORM_ROWS: _window_projection's rows on this card's quarter
        through q_norm and through the window's norm, rotation and rounding,
        before the gathers that carry them. Each of these works row by row.
        The first of the two is None with ``window_only``."""
        if dense_tm.fused(self.wq_a, x) is not None:
            raise RuntimeError("VLLM_V41_NORM_ROWS excludes the fused prompt projections")
        rows = _PrefillRows.split(len(x))
        local = x[rows.part]
        window = self.kv_norm(self.wkv(local))
        angles = self.shared.step_angles(self.ratio)
        window = self._turned(
            window,
            positions[rows.part],
            table,
            None if angles is None else angles[rows.part],
        )
        window = attention_qdq(window, inplace=True)
        if window_only:
            return None, rows.gather(window)
        return rows.gather(self.q_norm(self.wq_a(local))), rows.gather(window)

    def _turned(self, x, positions, table, angles=None):
        """apply_rope on rows this layer owns and reads nowhere else."""
        if angles is None:
            angles = self.shared.step_angles(self.ratio)
        if angles is None:
            return apply_rope(x, positions, table)
        return turn(x, angles)

    def _write_window(self, window, positions, valid, metadata):
        insert_latents(
            self.window_cache.kv_cache,
            window,
            positions,
            valid,
            metadata.block_table,
            block_size=metadata.block_size,
        )

    def forward(
        self, x, positions, table, *, local_wo: bool = False, keys_only: bool = False
    ):
        """``keys_only`` (VLLM_V41_SKIP_KEYS): store what a later step or stage
        reads of this layer, its rows, its keys and its window, and return None."""
        tokens = x.shape[0]
        _tmark("a.proj", tokens)
        metadata = (
            self.shared.metadata if self.ring_window else self.window_cache.metadata()
        )
        if keys_only and (
            metadata is None
            or self.shared.store is None
            or not self.ratio
            or not hasattr(self, "compressor")
        ):
            raise RuntimeError(
                f"VLLM_V41_SKIP_KEYS: layer {self.layer} does not store its own rows "
                "in the packed store on this step"
            )
        pending = None
        if (
            self.shared.prep_stream is not None
            and tokens == 6
            and self.ratio
            # Without compression the two index projections alone
            # do not pay for a second stream on the V100.
            and hasattr(self, "compressor")
            and hasattr(self, "indexer")
            and self.shared.store is not None
            and metadata is not None
            and FUSE_ATTN_PREP
            and torch.cuda.is_current_stream_capturing()
        ):
            pending = prepare_side.launch(
                self.shared.prep_stream,
                lambda: self._window_projection(x),
                lambda q, k: self._prep_fused(tokens, q, k, positions, table),
            )
            qr, query, window = pending.normalized, pending.query, pending.window
        elif _NORM_ROWS and _QKV_ROWS and self.ring_capable and _full_prompt(x):
            qr, window = self._window_rows(x, positions, table, window_only=keys_only)
            query = None if keys_only else self._turned(
                self.wq_b(qr).view(tokens, self.heads, 512), positions, table
            )
        else:
            qr, kv_low = self._window_projection(x)
            if FUSE_ATTN_PREP:
                query, window = self._prep_fused(tokens, qr, kv_low, positions, table)
            else:
                query = apply_rope(
                    self.wq_b(qr).view(tokens, self.heads, 512), positions, table
                )
                window = attention_qdq(apply_rope(self.kv_norm(kv_low), positions, table))
        if FUSE_ATTN_POST:
            ring_values = None
        if metadata is None:
            # Profile computes the dense paths but has no allocated KV pages.
            if hasattr(self, "compressor"):
                self.compressor(x, positions, profile=True)
            output = torch.zeros_like(query)
        else:
            valid = self.shared.valid
            if valid is None or valid.shape[0] != tokens:
                valid = metadata.slot_mapping[:tokens] >= 0
            _tmark("a.window_insert", tokens)
            if self.ring_window:
                arguments = dict(
                    window_block=metadata.block_size,
                    window_ring=self.window_ring,
                    window_values=window,
                )
            else:
                if pending is None:
                    self._write_window(window, positions, valid, metadata)
                arguments = dict(window_block=metadata.block_size)
            if self.ratio:
                # None on a stage that mirrors this layer's KV source: the
                # rows are in the stage's store, the source layer is not here.
                source = self.shared.layers.get(self.source)
                store = self.shared.store
                if source is None and store is None:
                    raise RuntimeError(
                        f"V4.1 layer {self.layer}: KV source {self.source} is on "
                        "another pipeline stage and this stage has no packed store"
                    )
                if hasattr(self, "compressor") and store is not None:
                    _tmark("a.compressor", tokens)
                    latent = self.compressor(x, positions)
                    key = self.indexer.prepare_keys(
                        latent, positions, valid, table, self.ratio, store, self.layer
                    )
                    compact = apply_rope(
                        latent, (positions - self.ratio + 1).clamp_min(0), table
                    )
                    store.insert_compressed(self.layer, compact, positions, valid)
                    if tokens > 8:
                        store.stage(self.layer, positions)
                    if self.export_rows:
                        if compact.dtype != torch.float16 or key.dtype != torch.float16:
                            raise RuntimeError(
                                f"V4.1 layer {self.layer}: exported KV rows are "
                                f"{compact.dtype} / {key.dtype}, the hand-off is FP16"
                            )
                        self.shared.export = (compact, key)
                    if keys_only:
                        if self.ring_window or self.anchor_ring:
                            insert_window_ring(self.window_ring, window, positions, valid)
                        return None
                elif hasattr(self, "compressor"):
                    _tmark("a.compressor", tokens)
                    latent = self.compressor(x, positions)
                    self.indexer.prepare_keys(
                        latent, positions, valid, table, self.ratio
                    )
                    compact = apply_rope(
                        latent, (positions - self.ratio + 1).clamp_min(0), table
                    )
                    compact = attention_qdq(
                        compact, fp4=True, group=16, e4m3_scale=True
                    )
                    compressed_metadata = self.compressor.cache.metadata()  # type: ignore[union-attr]
                    insert_latents(
                        self.compressor.cache.kv_cache,  # type: ignore[union-attr]
                        compact,
                        positions,
                        valid,
                        compressed_metadata.block_table,
                        block_size=compressed_metadata.block_size,
                        ratio=self.ratio,
                    )
                if hasattr(self, "indexer"):
                    _tmark("a.indexer", tokens)
                    if pending is not None:
                        pending.wait_for_index()
                    self.shared.topk = self.indexer(
                        x,
                        qr,
                        positions,
                        valid,
                        table,
                        None if source is None else source.indexer.k_cache,
                        self.ratio,
                        store,
                        self.source,
                        self.shared.step_angles(self.ratio),
                    )
                    if store is not None and tokens <= 8:
                        store.fill_selected(self.source, self.shared.topk, positions)
                if store is not None:
                    arguments.update(
                        ratio=self.ratio,
                        topk=self.shared.topk,
                        packed=(store, self.source),
                    )
                    if self.anchor_ring:
                        arguments.update(
                            window_ring=self.window_ring, window_values=window
                        )
                else:
                    compressed_metadata = source.compressor.cache.metadata()
                    arguments.update(
                        compressed_cache=source.compressor.cache.kv_cache,
                        compressed_table=compressed_metadata.block_table,
                        compressed_block=compressed_metadata.block_size,
                        ratio=self.ratio,
                        topk=self.shared.topk,
                    )
            if pending is not None:
                pending.wait_for_attention()
                logger.info_once("V4.1 graph captured PREP_SIDE6", scope="process")
                if not self.ring_window:
                    self._write_window(window, positions, valid, metadata)
            _tmark("a.attend", tokens)
            if envs.VLLM_V41_ATTEND6:
                output = six_rows.attend(
                    query, positions, valid, self.attn_sink,
                    self.shared.step_angles(self.ratio), arguments,
                )
                if output is not None:
                    return self._project_quantized(
                        output.view(tokens, self.groups, 4096), local_wo=local_wo
                    )
            output = attend_paged_latents(
                query,
                positions,
                valid,
                None if self.ring_window else self.window_cache.kv_cache,
                metadata.block_table,
                self.attn_sink,
                **arguments,
            )
            if self.ring_window or self.anchor_ring:
                if FUSE_ATTN_POST:
                    ring_values = (window, valid)
                else:
                    insert_window_ring(self.window_ring, window, positions, valid)
        _tmark("a.out_proj", tokens)
        if _PREFILL_SCRATCH_REUSE and self.ring_capable and tokens > 8:
            # Fresh attention output is dead after inverse RoPE and QDQ.
            # Keep deferred ring writes before consuming the output scratch.
            if FUSE_ATTN_POST and ring_values is not None:
                values, valid = ring_values
                insert_window_ring(self.window_ring, values, positions, valid)
            return self._project_quantized(
                reuse_attention_output(
                    output,
                    positions,
                    table,
                    self.groups,
                    self.shared.step_angles(self.ratio),
                )
            )
        if FUSE_ATTN_POST:
            return self._post_fused(
                output, positions, table, ring_values, local_wo=local_wo
            )
        output = apply_rope(output, positions, table, inverse=True)
        return self.project_output(output, local_wo=local_wo)

    def project_output(self, output, *, local_wo: bool = False):
        tokens = output.shape[0]
        output = attention_qdq(output.reshape(tokens, self.groups, 4096))
        # Each O group needs only its own 1024 rows. Grouped kernels read
        # those original rows directly; larger prefill batches retain the
        # bounded GEMM path without another weight bank.
        projected = dense_tm.grouped_wo_a(
            self.wo_a, output, target_prefill=self.ring_capable
        )
        grouped = getattr(self.wo_a.quant_method, "apply_grouped", None)
        if projected is None and grouped is not None:
            projected = grouped(self.wo_a, output)
        if projected is None:
            projected = torch.cat(
                [
                    self.wo_a(output[:, group].contiguous())[
                        :, group * 1024 : (group + 1) * 1024
                    ]
                    for group in range(self.groups)
                ],
                dim=-1,
            )
        if local_wo:
            return self._local_wo_b(projected)
        return self.wo_b(projected)

    def _prep_fused(self, tokens, qr, kv_low, positions, table):
        # VLLM_V41_FUSE_ATTN_PREP: forward's query and window lines, one launch.
        q_high = self.wq_b(qr).view(tokens, self.heads, 512)
        angles = self.shared.step_angles(self.ratio)
        prepared = attn_prep(
            q_high, kv_low, self.kv_norm.weight, self.kv_norm.eps, positions, table, angles
        )
        if prepared is not None:
            return prepared
        query = self._turned(q_high, positions, table)
        window = attention_qdq(self._turned(self.kv_norm(kv_low), positions, table))
        return query, window

    def _post_fused(
        self, output, positions, table, ring_values, *, local_wo: bool = False
    ):
        # VLLM_V41_FUSE_ATTN_POST: the deferred window ring insert, the inverse
        # RoPE and project_output's QDQ in one launch, then its projections.
        values, valid = ring_values if ring_values is not None else (None, None)
        ring = self.window_ring if ring_values is not None else None
        quantized = attn_post(
            output,
            positions,
            table,
            self.groups,
            ring,
            values,
            valid,
            self.shared.step_angles(self.ratio),
        )
        if quantized is not None:
            return self._project_quantized(quantized, local_wo=local_wo)
        if ring_values is not None:
            insert_window_ring(self.window_ring, values, positions, valid)
        output = apply_rope(output, positions, table, inverse=True)
        return self.project_output(output, local_wo=local_wo)

    def _project_quantized(self, output, *, local_wo: bool = False):
        # project_output after its attention_qdq. A copy: project_output stays
        # as it was for the knob-off path and V41DraftAttention.
        projected = dense_tm.grouped_wo_a(
            self.wo_a, output, target_prefill=self.ring_capable
        )
        grouped = getattr(self.wo_a.quant_method, "apply_grouped", None)
        if projected is None and grouped is not None:
            projected = grouped(self.wo_a, output)
        if projected is None:
            projected = torch.cat(
                [
                    self.wo_a(output[:, group].contiguous())[
                        :, group * 1024 : (group + 1) * 1024
                    ]
                    for group in range(self.groups)
                ],
                dim=-1,
            )
        if local_wo:
            return self._local_wo_b(projected)
        return self.wo_b(projected)

    def _local_wo_b(self, projected: torch.Tensor) -> torch.Tensor:
        # RowParallelLinear's bias-free local multiply on this exact branch.
        # The immediately following transition owns its four-rank sum.
        from vllm.model_executor.layers.linear import _maybe_sm70_dense_forward

        layer = self.wo_b
        if not (
            layer.input_is_parallel and layer.bias is None and layer.tp_size == 4
            and layer.reduce_results and not layer.return_bias and len(projected) == 6
        ):
            raise ValueError("PUSH_HC6 needs the six-row local V4.1 output projection")
        local = _maybe_sm70_dense_forward(layer, projected, None)
        if local is None:
            local = layer.quant_method.apply(layer, projected, None)
        return local


class V41Block(nn.Module):
    attention_cls = V41Attention
    moe_cls = V41MoE

    def __init__(self, vllm_config, layer, shared, prefix, engram=True):
        """engram=False: this layer's Engram is applied by the stage before
        (contract.StagePlan.upstream_engram); the block is built without it."""
        super().__init__()
        c = vllm_config.model_config.hf_text_config
        self.attn = self.attention_cls(
            c, vllm_config.quant_config, layer, shared, prefix + ".attn"
        )
        self.ffn = self.moe_cls(vllm_config, prefix + ".ffn")
        self.attn_norm, self.ffn_norm = V41Norm(c.hidden_size), V41Norm(c.hidden_size)
        for branch in ("attn", "ffn"):
            for part, shape in (
                ("fn", (24, 4 * c.hidden_size)),
                ("base", (24,)),
                ("scale", (3,)),
            ):
                self.register_parameter(
                    f"hc_{branch}_{part}",
                    nn.Parameter(
                        torch.empty(shape, dtype=torch.float32), requires_grad=False
                    ),
                )
        self.engram = (
            V41Engram(c, vllm_config.quant_config, layer, prefix + ".engram")
            if layer in c.engram_layer_ids and engram
            else None
        )

    def forward(self, x, positions, previous_pre, table):
        pre, post, comb = hc_mixes(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        inputs = collapse_hc(x, previous_pre, self.attn_norm.weight)
        x = expand_hc(self.attn(inputs, positions, table), x, post, comb)
        next_pre, post, comb = hc_mixes(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        inputs = collapse_hc(x, pre, self.ffn_norm.weight)
        return expand_hc(self.ffn(inputs), x, post, comb), next_pre


def v41_stage_plan(config) -> StagePlan:
    """This PP stage's plan (``contract.stage_plans``): its layers, the KV
    source it mirrors or exports, the Engram rows it receives or sends and
    whether it commits per-step state.

    Raises for a layout the build is not qualified for. Two stages split at
    20 (only the four-stream HC residual crosses, ``pp_split_problem``);
    three stages start at 0, 14 and 28 (VLLM_PP_LAYER_PARTITION=14,14,12).
    """
    from vllm.distributed.utils import get_pp_indices

    pp = get_pp_group()
    layers = config.num_hidden_layers
    bounds = [get_pp_indices(layers, rank, pp.world_size) for rank in range(pp.world_size)]
    plan = stage_plans(config, tuple(first for first, _ in bounds))[pp.rank_in_group]
    if (plan.first, plan.stop) != tuple(bounds[pp.rank_in_group]):
        raise ValueError(
            f"V4.1 stage plan {plan.first}-{plan.stop} differs from the pipeline "
            f"partition {bounds[pp.rank_in_group]}"
        )
    return plan


def v41_pipeline_plans(config) -> tuple[StagePlan, ...]:
    """Every PP stage's plan, for a rule that looks at the stage before or after this one."""
    from vllm.distributed.utils import get_pp_indices

    pp = get_pp_group()
    layers = config.num_hidden_layers
    return stage_plans(
        config, tuple(get_pp_indices(layers, rank, pp.world_size)[0] for rank in range(pp.world_size))
    )


def v41_stage_bounds(config):
    """[start, end) of this PP stage's target layers (``v41_stage_plan``)."""
    plan = v41_stage_plan(config)
    return plan.first, plan.stop


class DeepseekV41Model(nn.Module, EagleModelMixin):
    v41_slots = None
    # VLLM_V41_MULTI_ROWS: the open multi-request step's plan (the runner
    # sets it around the forward; group_step.py).
    v41_plan: group_step.StepPlan | None = None
    # VLLM_V41_PP_ROUND_AS (_init_round_as): this stage's own two cuts.
    _v41_enters_inside = _v41_leaves_inside = False

    def __init__(self, vllm_config, prefix):
        super().__init__()
        c = self.config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.stage = v41_stage_plan(c)
        # The embedding table: where tokens enter (first stage) and where the
        # drafter runs (last stage). A stage between them never reads it.
        self.embed_tokens = (
            VocabParallelEmbedding(
                c.vocab_size,
                c.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=prefix + ".embed_tokens",
            )
            if self.stage.holds_embedding
            else PPMissingLayer()
        )
        shared = _SharedAttention()
        # Global layer ids are kept: list index == checkpoint layer id, and
        # layers owned by the other stage are PPMissingLayer placeholders.
        self.start_layer, self.end_layer = self.stage.first, self.stage.stop
        self._init_round_as(c)
        if self.stage.mirror_source is not None and not _PACKED_KV:
            raise ValueError(
                f"V4.1 stage of layers {self.start_layer}-{self.end_layer - 1} mirrors "
                f"KV source {self.stage.mirror_source}: it needs VLLM_V41_PACKED_KV=1"
            )
        self.layers = nn.ModuleList(
            [
                V41Block(
                    vllm_config, i, shared, prefix + f".layers.{i}",
                    engram=i != self.stage.upstream_engram,
                )
                if self.start_layer <= i < self.end_layer
                else V41TailEngram(
                    c, vllm_config.quant_config, i, prefix + f".layers.{i}"
                )
                if i == self.stage.tail_engram
                else PPMissingLayer()
                for i in range(c.num_hidden_layers)
            ]
        )
        if _PACKED_KV:
            from vllm.distributed import get_tp_group

            from .kv_store import V41PackedKV

            # One store per stage over its own KV sources ({2, 8, 14} | {20}
            # with two stages) and the source it mirrors, if any ({2, 8} |
            # {14, 20} | a mirror of 20 with three); the memfd handshake is
            # per TP group, so stages never share it.
            shared.store = V41PackedKV(
                {layer: c.compress_ratios[layer] for layer in self.stage.store_sources},
                vllm_config.model_config.max_model_len,
                torch.device("cuda", torch.accelerator.current_device_index()),
                get_tp_group(),
            )
        # Handle for restore_prefix (VLLM_V41_HOT_REFILL, 1Cat #1341).
        self._v41_shared = shared
        self.norm = (
            V41Norm(c.hidden_size) if get_pp_group().is_last_rank else PPMissingLayer()
        )
        for name, shape, dtype in (
            ("token_map", (c.vocab_size,), torch.int32),
            ("primes", (2, 24), torch.int64),
            ("offsets", (2, 24), torch.int64),
            ("multipliers", (2, 4), torch.int64),
        ):
            self.register_parameter(
                "engram_" + name,
                nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False),
            )
        self.register_buffer("window_rope", rope_table(), persistent=False)
        self.register_buffer(
            "compressed_rope", rope_table(compressed=True), persistent=False
        )
        self.step_rope = StepRope(self.window_rope.device) if _STEP_ROPE else None
        self.register_buffer(
            "pending_length", torch.zeros(1, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "pending_position", torch.zeros(1, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "pending_prefill", torch.ones(1, dtype=torch.bool), persistent=False
        )
        self.hash_state: V41EngramHashState | None = None
        self.engram_io: SharedEngramIO | HandedEngram | None = None
        # PP: a stage that owns committed per-step state (the Engram hash on
        # the first stage, the ratio-2 compressors of its own KV sources) and
        # is not the last stage never samples, so it commits its own forwards
        # (pp_commit.py). With three stages that is the first and the middle.
        self.stage_commit = (
            StageCommit() if self.stage.commits and not self.stage.is_last else None
        )
        # Per forward: whether attention metadata exists (a profile forward
        # has none).
        self._v41_has_metadata = False
        self.start_side = StartSide() if envs.VLLM_V41_START_SIDE else None
        self.register_buffer(
            "stage_commit_count", torch.zeros(1, dtype=torch.int64), persistent=False
        )
        # VLLM_V41_PREFILL_SKIP_ROWS (prefill_skip.py): in a skipped prefill
        # step the last stage stops after the last KV source's attention.
        # prefill_skip_bind sets _v41_skip_layer for one forward only.
        self._v41_skip_rows = prefill_skip.skip_rows()
        self._v41_skip_after = max(c.kv_source_layer_ids)
        self._v41_skip_eligible = (
            self._v41_skip_rows > 0
            and get_pp_group().is_last_rank
            and self.end_layer > self._v41_skip_after
        )
        # Whether the stage before this one may hand over a chunk it stopped early on (_handed_residual).
        self._v41_prev_skips = False
        if _MID_PREFILL_SKIP:
            self._init_mid_prefill_skip(c)
        self._v41_skip_layer: int | None = None
        self._v41_skip_steps = 0
        if self._v41_skip_eligible and get_tensor_model_parallel_rank() == 0:
            logger.info(
                "%s=%d active: prefill steps ending >= %d rows before the "
                "prompt end skip layers %d-%d on this stage.",
                prefill_skip.KNOB,
                self._v41_skip_rows,
                self._v41_skip_rows,
                max(self.start_layer, self._v41_skip_after + 1),
                self.end_layer - 1,
            )
        for name, on in _PROMPT_SWITCHES.items():
            logger.info(
                "%s=%d active (stage %d, TP rank %d)",
                name, on, self.stage.rank, get_tensor_model_parallel_rank(),
            )
        # M1: called eagerly with (hidden, pre) at a real or simulated stage
        # boundary (benchmarks/deepseek_v41/tools/pp2_m1.py).
        self.pp_boundary_tap: Callable[[torch.Tensor, torch.Tensor], None] | None = None
        if _PP_BOUNDARY_SIM and not 0 < _PP_BOUNDARY_SIM < c.num_hidden_layers:
            raise ValueError(
                f"VLLM_V41_PP_BOUNDARY_SIM={_PP_BOUNDARY_SIM} is not a layer "
                f"boundary inside 1..{c.num_hidden_layers - 1}"
            )

    @property
    def tail_engram(self):
        """The Engram of the next stage's first layer, applied here after this
        stage's last layer (contract.StagePlan.tail_engram): that layer's own
        module, held at its checkpoint place ``layers[L].engram``, with the
        first stage's sidecar reader, or on the second stage with the rows the
        first hands it. None on every other stage."""
        tail = self.stage.tail_engram
        return None if tail is None else self.layers[tail].engram

    def prepare_postload(self):
        # Engram, its hash state and the sidecar reader belong to the first
        # pipeline stage only; later stages never open the Engram sidecar.
        if self.engram_io is not None:
            return
        c = self.config
        path = self.vllm_config.load_config.model_loader_extra_config["engram_path"]
        if not self.stage.is_first:
            if self.stage.tail_engram is not None:
                channel = tuple(c.engram_layer_ids).index(self.stage.tail_engram)
                self.engram_io = HandedEngram(
                    path, channel, self.pending_length.device
                )
            return
        maximum = self.vllm_config.scheduler_config.max_num_batched_tokens
        self.hash_state = V41EngramHashState(
            self.engram_token_map,
            self.engram_primes,
            self.engram_offsets,
            self.engram_multipliers,
            pad_token_id=c.engram_pad_token_id,
            max_tokens=maximum,
            max_context=max(16384, self.vllm_config.model_config.max_model_len),
        )
        self.engram_io = SharedEngramIO(path, max_tokens=maximum)

    def chunk_engram_io(self):
        """VLLM_V41_READ_SLICES: a second reader (or, behind the first stage, a
        second place for handed rows) for a prompt chunk that waits between two
        layers while rounds look up theirs. None where no Engram is applied."""
        if self.engram_io is None:
            return None
        c = self.config
        path = self.vllm_config.load_config.model_loader_extra_config["engram_path"]
        if self.stage.is_first:
            return SharedEngramIO(
                path,
                max_tokens=self.vllm_config.scheduler_config.max_num_batched_tokens,
                for_chunks=True,
            )
        channel = tuple(c.engram_layer_ids).index(self.stage.tail_engram)
        return HandedEngram(path, channel, self.pending_length.device)

    def v41_init_slots(self, num_slots):
        """VLLM_V41_MULTI_SEQ: one copy of the per-request state per slot.
        After prepare_postload (the hash state exists) and before any forward;
        collective over the TP group (the packed KV arenas)."""
        from vllm.distributed import get_tp_group

        from .slots import V41Slots

        self.v41_slots = V41Slots(self, num_slots, get_tp_group())

    def v41_bind_slot(self, slot, new_sequence):
        assert self.v41_slots is not None
        self.v41_slots.bind(slot)
        if new_sequence and self.stage_commit is not None:
            # Position 0 resets the device protocol; drop an armed forward of
            # the slot's previous sequence (pp_commit.py).
            self.stage_commit.reset()

    def forward(
        self, input_ids, positions, inputs_embeds=None, intermediate_tensors=None
    ):
        if multi_rows.current() is not None:
            result = self._forward_group(
                input_ids, positions, inputs_embeds, intermediate_tensors
            )
            _join_expert_writebacks()
            return result
        return run_to_end(
            self.parts(input_ids, positions, inputs_embeds, intermediate_tensors, None)
        )

    def parts(
        self, input_ids, positions, inputs_embeds, intermediate_tensors, halves: bool | None
    ) -> Parts[Any]:
        """One request's forward. ``halves`` None: it runs through. Otherwise
        (VLLM_V41_READ_SLICES) it stops behind every layer, with True also
        between a layer's attention and its experts, and whoever drives it may
        run other requests before it goes on. What those overwrite is put by
        and put back by the driver (v41_read_lane.Shelf), not here."""
        if halves is not None and not _HC_FUSED:
            raise RuntimeError("VLLM_V41_READ_SLICES cuts the fused layer loop only")
        tokens = positions.numel()
        if (
            _EMPTY_CACHE_TOKENS
            and tokens >= _EMPTY_CACHE_TOKENS
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Long prefill passes fragment the caching allocator; return the
            # previous pass's free segments so driver-free VRAM stays >= 1 GB.
            # VLLM_V41_HANDOFF_RELEASE (S2): unset = this release, as before.
            from . import handoff_release

            handoff_release.release_entry(tokens, self._v41_sends_hidden())
        # This stage's first layer anchors the per-step metadata.
        anchor = self.layers[self.start_layer].attn
        metadata = anchor.window_cache.metadata()
        anchor.shared.metadata = metadata
        if (
            prompt_cache.ENABLED
            and metadata is not None
            and prompt_cache.wants(tokens)
            and (
                self._v41_skip_layer is None
                # A stage that starts behind the skip has nothing to multiply.
                or (_SKIP_SPLIT and self.start_layer <= self._v41_skip_layer)
            )
            and not torch.cuda.is_current_stream_capturing()
        ):
            prompt_cache.borrow(
                self._v41_shared.store,
                self.end_layer - self.start_layer,
                sum(
                    self.stage.first <= e < self.stage.stop
                    and e != self.stage.upstream_engram
                    or e == self.stage.tail_engram
                    for e in self.config.engram_layer_ids
                ),
            )
        valid = metadata.slot_mapping[:tokens] >= 0 if metadata is not None else None
        anchor.shared.valid = valid
        anchor.shared.export = None
        anchor.shared.angles = None
        if self.step_rope is not None and tokens <= STEP_ROWS:
            anchor.shared.angles = self.step_rope.fill(
                positions, self.window_rope, self.compressed_rope
            )
        self._v41_has_metadata = metadata is not None
        side = self.start_side if tokens <= DECODE_ROWS else None
        if metadata is not None:
            with contextlib.nullcontext() if side is None else side.beside():
                if self.start_layer == 0:
                    # Engram and its hash state live on the first stage only.
                    assert (
                        self.hash_state is not None
                        and self.engram_io is not None
                        and self.engram_io.runtime is not None
                    )
                    hashes = self.hash_state(input_ids, positions, valid)
                    self.engram_io.runtime.prefetch(hashes)
                # Every stage: the first commits from these, the last clips its
                # samples with them (output_budget).
                self.pending_length.fill_(tokens)
                self.pending_position.copy_(positions[:1])
                self.pending_prefill.copy_(metadata.is_prefilling[:1])
        if intermediate_tensors is None:
            if self.start_layer != 0:
                raise ValueError("V4.1 pipeline stage needs the previous HC residual")
            hidden = (
                self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            )
            # FP16 cannot carry the full HC residual range of valid special
            # tokens. Keep only this stream in FP32; collapse+RMSNorm returns
            # FP16 at every dense/attention/expert input boundary.
            edges = self._edge_rows(tokens)
            if edges is not None:
                hidden = edges.open(hidden)
            else:
                hidden = hidden.float()[:, None].expand(-1, 4, -1).contiguous()
            pre = torch.zeros(tokens, 4, device=hidden.device, dtype=torch.float32)
            pre[:, 0] = 1
        else:
            # The previous stage's expanded residual and the collapse weights
            # of its last FFN; this stage starts with the reference mixes.
            hidden, pre = self._handed_residual(intermediate_tensors, tokens)
            self._receive_extras(intermediate_tensors, positions, valid, metadata)
        auxiliary: Any = []
        if _HC_FUSED:
            result = yield from self._fused_parts(
                hidden, positions, pre, metadata, valid, auxiliary, halves
            )
            _join_expert_writebacks()
        else:
            result = self._forward_reference(
                hidden, positions, pre, metadata, valid, auxiliary
            )
            _join_expert_writebacks()
        if side is not None:
            side.join()
        if (
            _EMPTY_CACHE_TOKENS
            and tokens >= _EMPTY_CACHE_TOKENS
            and not torch.cuda.is_current_stream_capturing()
        ):
            # VLLM_V41_HANDOFF_RELEASE=exit (S2): a sending stage releases here,
            # before its hand-off is returned; default: no-op.
            from . import handoff_release

            handoff_release.release_exit(tokens, self._v41_sends_hidden())
        if isinstance(result, IntermediateTensors):
            return result
        return (result, auxiliary) if auxiliary else result

    def _forward_group(self, input_ids, positions, inputs_embeds, intermediate_tensors):
        """A multi-request decode step (group_step.py): per-sequence parts per
        request with its slot bound, everything else on the stacked rows."""
        step = multi_rows.current()
        plan = self.v41_plan
        tokens = positions.numel()
        if self.stage.receives[2:] or self.stage.sends[2:] or self.tail_engram is not None:
            raise RuntimeError(
                "V4.1 multi-request steps (VLLM_V41_MULTI_ROWS) are not ported to "
                f"three stages: this stage receives {self.stage.receives}, "
                f"sends {self.stage.sends} and applies the Engram of layer "
                f"{self.stage.tail_engram} at its end"
            )
        if plan is None or plan.segments != step or tokens != step.total:
            raise RuntimeError(
                f"V4.1 multi-request step {step} with plan {plan} and {tokens} rows"
            )
        if self.v41_slots is None:
            raise RuntimeError("V4.1 multi-request steps need the slots (MULTI_SEQ)")
        if not _HC_FUSED or _PRED_STATS or _PREFETCH_HINTS:
            raise RuntimeError(
                "V4.1 multi-request steps run the fused HC forward without "
                "VLLM_V41_PRED_STATS / VLLM_V41_PREFETCH"
            )
        if getattr(self, "_v41_skip_layer", None) is not None:
            raise RuntimeError("V4.1 multi-request steps are decode steps (no skip)")
        context = get_forward_context()
        batch = context.attn_metadata
        if batch is None:
            raise RuntimeError("V4.1 multi-request step without attention metadata")
        requests = group_step.requests(plan, batch)
        anchor = self.layers[self.start_layer].attn
        shared = anchor.shared
        shared.angles = None  # each request's layers see their own rows only
        prefix = anchor.window_cache.prefix
        hashes = []
        for r in requests:
            self.v41_slots.bind(r.slot)
            metadata = r.metadata[prefix]
            valid = metadata.slot_mapping >= 0
            if self.start_layer == 0:
                assert self.hash_state is not None
                hashes.append(
                    self.hash_state(input_ids[r.rows], positions[r.rows], valid)
                )
            self.pending_length.fill_(r.end - r.begin)
            self.pending_position.copy_(positions[r.begin : r.begin + 1])
            self.pending_prefill.copy_(metadata.is_prefilling[:1])
        if hashes:
            assert self.engram_io is not None and self.engram_io.runtime is not None
            self.engram_io.runtime.prefetch(torch.cat(hashes).contiguous())

        def per_request(call):
            outputs = []
            try:
                for r in requests:
                    self.v41_slots.bind(r.slot)
                    context.attn_metadata = r.metadata
                    shared.metadata = r.metadata[prefix]
                    shared.valid = shared.metadata.slot_mapping >= 0
                    shared.topk = r.topk
                    outputs.append(call(r))
                    r.topk = shared.topk
            finally:
                context.attn_metadata = batch
            return outputs

        def transition(residual, y, post, comb, collapse_pre, norm, *mix):
            # The fused HC transition per request (its kernel holds <= 8 rows).
            parts = [
                hc_transition(
                    residual[r.rows], y[r.rows], post[r.rows], comb[r.rows],
                    collapse_pre[r.rows], norm, *mix,
                )
                for r in requests
            ]
            inputs = torch.cat([p[0] for p in parts])
            if parts[0][1] is None:
                return inputs, None
            return inputs, tuple(
                torch.cat([p[1][k] for p in parts]) for k in range(3)
            )

        if intermediate_tensors is None:
            if self.start_layer != 0:
                raise ValueError("V4.1 pipeline stage needs the previous HC residual")
            hidden = (
                self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            )
            hidden = hidden.float()[:, None].expand(-1, 4, -1).contiguous()
            pre = torch.zeros(tokens, 4, device=hidden.device, dtype=torch.float32)
            pre[:, 0] = 1
        else:
            hidden, pre = intermediate_tensors["hidden"], intermediate_tensors["pre"]
        auxiliary: Any = []
        state = None
        layers = list(self.layers)
        end = self.end_layer
        for i in range(self.start_layer, end):
            layer = layers[i]
            if layer.engram is not None:
                engram = layer.engram
                embedding = self.engram_io.runtime.lookup(engram.channel, tokens)

                def engram_rows(r, engram=engram, embedding=embedding):
                    projected = tensor_model_parallel_all_gather(
                        engram.wkv(embedding[r.rows].contiguous()), dim=-1
                    )
                    return apply_engram_gate(
                        hidden[r.rows], projected, engram.q_weight, engram.k_weight,
                        shared.valid, inplace=True,
                    )

                per_request(engram_rows)  # in place on each request's rows
                state = None
            if i in self.aux_hidden_state_layers:
                auxiliary.append(hidden.mean(1).mul_(2.0**-6).half())
            if state is None:
                attn_mix = hc_mixes(
                    hidden, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
                )
                inputs = collapse_hc(hidden, pre, layer.attn_norm.weight)
            else:
                inputs, attn_mix = state
            table = self.compressed_rope if layer.attn.ratio else self.window_rope
            y = torch.cat(
                per_request(
                    lambda r, layer=layer, inputs=inputs, table=table: layer.attn(
                        inputs[r.rows].contiguous(), positions[r.rows], table
                    )
                )
            )
            inputs, ffn_mix = transition(
                hidden, y, attn_mix[1], attn_mix[2], attn_mix[0],
                layer.ffn_norm.weight, layer.hc_ffn_fn, layer.hc_ffn_scale,
                layer.hc_ffn_base,
            )
            y = layer.ffn(inputs)
            pre = ffn_mix[0]
            following = layers[i + 1] if i + 1 < end else None
            if self._stage_boundary(i):
                hidden = expand_hc(y, hidden, ffn_mix[1], ffn_mix[2], inplace=True)
                state = None
                handed = self._hand_off(i, hidden, pre)
                if handed is not None:
                    return handed
            elif following is not None and following.engram is None:
                state = transition(
                    hidden, y, ffn_mix[1], ffn_mix[2], pre,
                    following.attn_norm.weight, following.hc_attn_fn,
                    following.hc_attn_scale, following.hc_attn_base,
                )
            elif following is not None:
                hidden = expand_hc(y, hidden, ffn_mix[1], ffn_mix[2], inplace=True)
                state = None
            else:
                result, _ = transition(
                    hidden, y, ffn_mix[1], ffn_mix[2], pre, self.norm.weight
                )
                return (result, auxiliary) if auxiliary else result
        raise AssertionError("V4.1 group forward requires at least one layer")

    def _stage_rows(self, tokens: int) -> _PrefillRows | None:
        """The row split of this forward's residual (VLLM_V41_HC_ROWS)."""
        if (
            not _HC_ROWS
            or not self._v41_has_metadata
            or (
                getattr(self, "_v41_skip_layer", None) is not None and not _SKIP_SPLIT
            )
        ):
            return None
        return _PrefillRows.for_stage(self.start_layer, self.end_layer, tokens)

    def _edge_rows(self, tokens: int) -> _PrefillRows | None:
        return self._stage_rows(tokens) if _EDGE_ROWS and _HC_FUSED else None

    def _init_round_as(self, config) -> None:
        """VLLM_V41_PP_ROUND_AS: which of this stage's two cuts round as inside a stage."""
        first, stop = self.start_layer, self.end_layer
        if _ROUND_AS is None:
            return
        # Before an Engram layer both forms are the edge's: nothing to choose.
        engrams = set(config.engram_layer_ids)
        within = sorted(i for i in _ROUND_AS - engrams if first < i < stop)
        if within:
            raise ValueError(
                f"VLLM_V41_PP_ROUND_AS names layer {within[0]}, inside this stage of layers "
                f"{first}-{stop - 1}: a boundary inside a stage cannot round as a cut yet"
            )
        edges = _ROUND_AS | engrams | {0, config.num_hidden_layers}
        self._v41_enters_inside, self._v41_leaves_inside = first not in edges, stop not in edges
        if not (self._v41_enters_inside or self._v41_leaves_inside):
            return
        if not _HC_FUSED or (_HC_ROWS and not _EDGE_ROWS):
            raise ValueError(
                "VLLM_V41_PP_ROUND_AS needs VLLM_V41_HC_FUSED=1, and VLLM_V41_EDGE_ROWS=1 with VLLM_V41_HC_ROWS=1"
            )
        logger.info(
            "VLLM_V41_PP_ROUND_AS=%s: stage of layers %d-%d, the cut before it %s, the cut after it %s.",
            ",".join(map(str, sorted(_ROUND_AS))), first, stop - 1,
            "rounds as inside a stage" if self._v41_enters_inside else "stays a cut",
            "rounds as inside a stage" if self._v41_leaves_inside else "stays a cut",
        )

    def _v41_sends_hidden(self):
        """Whether this stage hands its residual to a next PP stage."""
        return self.end_layer < len(self.layers)

    def _stage_boundary(self, i):
        """Whether the residual leaves after layer i: at the end of a stage
        that is not the last, or before VLLM_V41_PP_BOUNDARY_SIM."""
        following = i + 1
        return following < len(self.layers) and (
            following == self.end_layer or following == _PP_BOUNDARY_SIM
        )

    def _hand_off(self, i, hidden, pre, edges: _PrefillRows | None = None):
        """Stage boundary after layer i (expanded residual and collapse weights).

        With ``edges`` only this rank's rows of the residual are current.
        Returns the next stage's inputs at a real boundary, else None.
        """
        assert hidden.dtype == pre.dtype == torch.float32
        tap = self.pp_boundary_tap
        if tap is not None and not torch.cuda.is_current_stream_capturing():
            if edges is not None:
                raise RuntimeError("VLLM_V41_EDGE_ROWS=1 excludes a stage boundary tap")
            tap(hidden, pre)
        if i + 1 < self.end_layer:
            return None
        _tmark("end", hidden.shape[0])
        if _ATT_T["on"]:
            _treport(hidden.shape[0])
        if self.tail_engram is not None and self._v41_has_metadata:
            # The next stage's first layer is an Engram layer: its Engram goes
            # onto the residual here, by the call that layer itself makes when
            # it is on this stage (the second lookup of the forward, after
            # layer 1's). A profile forward (no metadata) hashed nothing.
            if edges is not None:
                hidden = self.tail_engram(
                    hidden, self.engram_io, self._v41_shared.valid, edges
                )
            else:
                hidden = self.tail_engram(hidden, self.engram_io, self._v41_shared.valid)
        if edges is not None:
            hidden = edges.complete(hidden)
        tensors = {"hidden": hidden, "pre": pre.contiguous()}
        tensors.update(self._send_extras(hidden.shape[0], hidden.device))
        if tuple(tensors) != self.stage.sends:
            raise RuntimeError(
                f"V4.1 hand-off keys {tuple(tensors)} differ from the stage plan's "
                f"{self.stage.sends}"
            )
        return IntermediateTensors(tensors)

    def _send_extras(self, tokens, device):
        """What leaves this stage besides the residual (contract.StagePlan):
        the rows of the KV source the next stage mirrors. A forward without
        attention metadata (a profile forward) wrote no KV: it sends zeros.
        """
        plan = self.stage
        extras = {}
        if plan.export_source is not None:
            shared = self._v41_shared
            exported, shared.export = shared.export, None
            if exported is None:
                if self._v41_has_metadata:
                    raise RuntimeError(
                        f"V4.1 KV source {plan.export_source} wrote no rows in a "
                        "forward that must hand them to the next stage"
                    )
                exported = (
                    torch.zeros((tokens, KV_ROW_WIDTH), dtype=torch.float16, device=device),
                    torch.zeros(
                        (tokens, INDEX_KEY_WIDTH), dtype=torch.float16, device=device
                    ),
                )
            rows, keys = exported
            if rows.shape != (tokens, KV_ROW_WIDTH) or keys.shape != (tokens, INDEX_KEY_WIDTH):
                raise RuntimeError(
                    f"V4.1 KV source {plan.export_source} exported "
                    f"{tuple(rows.shape)} / {tuple(keys.shape)} for {tokens} rows"
                )
            extras["kv_rows"], extras["index_keys"] = rows.contiguous(), keys.contiguous()
        if plan.sends_engram is not None:
            channel = tuple(self.config.engram_layer_ids).index(plan.sends_engram)
            extras["engram_rows"] = (
                self.engram_io.runtime.packed(channel, tokens)
                if self._v41_has_metadata
                else torch.zeros((tokens, ENGRAM_ROW_WORDS), dtype=torch.int32, device=device)
            )
        return extras

    def _receive_extras(self, intermediate_tensors, positions, valid, metadata):
        """What enters this stage besides the residual (contract.StagePlan).

        A mirrored KV source: the source layer's FP16 compressed latents and
        index keys of this forward's rows go into this stage's packed store by
        the calls the source layer itself made, in its order (index keys,
        latents, prefill staging), before any layer of this stage reads them.
        """
        plan = self.stage
        tokens = positions.numel()
        source = plan.mirror_source
        if metadata is None:
            return
        if "engram_rows" in plan.receives:
            self.engram_io.runtime.hand(intermediate_tensors["engram_rows"])
        if source is None:
            return
        store = self._v41_shared.store
        rows, keys = intermediate_tensors["kv_rows"], intermediate_tensors["index_keys"]
        if (
            rows.shape != (tokens, KV_ROW_WIDTH)
            or keys.shape != (tokens, INDEX_KEY_WIDTH)
            or rows.dtype != torch.float16
            or keys.dtype != torch.float16
        ):
            raise RuntimeError(
                f"V4.1 mirror of KV source {source}: handed rows "
                f"{tuple(rows.shape)} {rows.dtype} / {tuple(keys.shape)} {keys.dtype}"
            )
        ratio = store.sources[source]
        insert_packed_rows(
            store.index[source], keys, positions, valid, ratio=ratio, compressed=False
        )
        store.insert_compressed(source, rows, positions, valid)
        if tokens > 8:
            store.stage(source, positions)
        if plan.export_source == source:
            # The next stage mirrors the same source. The received buffer is
            # filled again by the next step while this send may be under way.
            self._v41_shared.export = rows.clone(), keys.clone()

    def _forward_reference(self, hidden, positions, pre, metadata, valid, auxiliary):
        skip = getattr(self, "_v41_skip_layer", None)
        for i in range(self.start_layer, self.end_layer):
            if skip is not None and i > skip:
                return self._prefill_skipped(hidden, auxiliary, i, pre)
            layer = self.layers[i]
            if layer.engram is not None and metadata is not None:
                if self.start_side is not None:
                    self.start_side.join()  # the rows it asked for are read here
                hidden = layer.engram(hidden, self.engram_io, valid)
            if i in self.aux_hidden_state_layers:
                auxiliary.append(hidden.mean(1).mul_(2.0**-6).half())
            table = self.compressed_rope if layer.attn.ratio else self.window_rope
            hidden, pre = layer(hidden, positions, pre, table)
            if self._stage_boundary(i):
                handed = self._hand_off(i, hidden, pre)
                if handed is not None:
                    return handed
        return collapse_hc(hidden, pre, self.norm.weight)

    def _forward_fused(self, hidden, positions, pre, metadata, valid, auxiliary):
        return run_to_end(
            self._fused_parts(hidden, positions, pre, metadata, valid, auxiliary, None)
        )

    def _fused_parts(
        self, hidden, positions, pre, metadata, valid, auxiliary, halves: bool | None
    ):
        # Each sublayer boundary is one fused transition (in-place expand, the
        # next sublayer's mixes, delayed collapse). A boundary falls back to the
        # reference mixes/collapse when Engram rewrites the residual, and at a
        # pipeline stage boundary (the next layer's parameters are elsewhere).
        state = None
        layers = list(self.layers)
        start, end = self.start_layer, self.end_layer
        skip = getattr(self, "_v41_skip_layer", None)
        rows = None
        if (
            _K23_GRAPH_SETTINGS and hidden.shape[0] == 6 and skip is None
            and torch.cuda.is_current_stream_capturing()
        ):
            logger.info_once(
                "V4.1 graph settings K23 %s", _K23_GRAPH_SETTINGS, scope="process"
            )
        transition = hc_transition
        push = None
        if (
            _PUSH_HC6 and hidden.shape[0] == 6 and skip is None
            and torch.cuda.is_current_stream_capturing()
        ):
            from vllm.model_executor.kernels.v41_push_hc6 import owner

            push = owner()
            transition = partial(six_rows.settle, push) if envs.VLLM_V41_SETTLE6 else push.transition
        edges = None
        if _HC_ROWS and metadata is not None and (skip is None or _SKIP_SPLIT):
            rows = self._stage_rows(hidden.shape[0])
            edges = rows if _EDGE_ROWS else None
            if rows is not None and any(
                layer.engram is not None for layer in layers[max(start, 1) + 1 : end]
            ):
                raise RuntimeError("V41_HC_ROWS would cross another Engram")
        # From the layer whose first transition keeps only this card's rows to
        # the stage's last, no sum is read outside those rows.
        exchange = None if rows is None else _rows_exchange()
        first_split = max(1, start)
        # A place to stop lies between two pieces: a layer, or half a layer.
        done, pieces = 0, 0
        if halves is not None:
            pieces = count_pieces(start, end, skip, halves)
            yield Progress(done, pieces)  # how many there are, before the first
        for i in range(start, end):
            if skip is not None and i > skip:
                return self._prefill_skipped(hidden, auxiliary, i, pre)
            layer = layers[i]
            _tmark("engram", hidden.shape[0])
            if layer.engram is not None and metadata is not None:
                if self.start_side is not None:
                    self.start_side.join()  # the rows it asked for are read here
                if edges is not None:
                    hidden = layer.engram(hidden, self.engram_io, valid, edges)
                else:
                    hidden = layer.engram(hidden, self.engram_io, valid)
                state = None
            _tmark("hc_pre", hidden.shape[0])
            if i in self.aux_hidden_state_layers:
                if rows is not None and i > max(1, start):
                    auxiliary.append(rows.auxiliary(hidden))
                else:
                    auxiliary.append(hidden.mean(1).mul_(2.0**-6).half())
            if state is not None:
                inputs, attn_mix = state
            elif i == start and self._v41_enters_inside:
                enter = _mix_as_inside if edges is None else edges.first_mix_as_inside
                inputs, attn_mix = enter(
                    hidden, pre, layer.attn_norm.weight,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                )
            elif edges is not None:
                inputs, attn_mix = edges.first_mix(
                    hidden, pre, layer.attn_norm.weight,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                )
            else:
                attn_mix = hc_mixes(
                    hidden, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
                )
                inputs = collapse_hc(hidden, pre, layer.attn_norm.weight)
            table = self.compressed_rope if layer.attn.ratio else self.window_rope
            if exchange is not None and i == first_split:
                exchange.open(hidden.shape[0])
            keys_only = _SKIP_KEYS and i == skip
            if keys_only:
                y = layer.attn(inputs, positions, table, keys_only=True)
            elif push is not None:
                y = layer.attn(inputs, positions, table, local_wo=True)
            else:
                y = layer.attn(inputs, positions, table)
            if skip is not None and i == skip:
                # The last KV source's attention wrote its KV; its FFN and
                # the layers after it feed only skipped rows.
                if exchange is not None and i >= first_split:
                    exchange.close(2 * (i - first_split) + (0 if keys_only else 1))
                return self._prefill_skipped(hidden, auxiliary, i + 1, pre)
            _tmark("hc_mid", hidden.shape[0])
            if rows is not None and i == (start if edges is not None else max(1, start)):
                transition = rows.transition
            inputs, ffn_mix = transition(
                hidden,
                y,
                attn_mix[1],
                attn_mix[2],
                attn_mix[0],
                layer.ffn_norm.weight,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
            )
            if _PRED_STATS:
                layer.ffn._v41_index = i
                _predict_next(layers[:end], i, inputs)
            if _PREFETCH_HINTS:
                gates = getattr(self, "_v41_gates", None)
                if gates is None:
                    # Routers of this stage's layers; hint() bounds by len().
                    gates = (
                        [None] * start
                        + [
                            (l.ffn.gate.weight, l.ffn.gate.bias)  # noqa: E741
                            for l in layers[start:end]  # noqa: E741
                        ]
                    )
                    self._v41_gates = gates
                publish_prefetch_hints(gates, i, inputs)
            if halves:
                done += 1
                _join_expert_writebacks()
                yield Progress(done, pieces)
            _tmark("ffn(moe+shared)", hidden.shape[0])
            if (
                push is not None and i + 1 < end and not self._stage_boundary(i)
                and layers[i + 1].engram is None
            ):
                y = (
                    six_rows.partials(layer.ffn, inputs)
                    if envs.VLLM_V41_SETTLE6
                    else layer.ffn.experts.forward_partials(inputs, layer.ffn.gate(inputs))
                )
            else:
                y = layer.ffn(inputs)
            _tmark("hc_post", hidden.shape[0])
            pre = ffn_mix[0]
            if exchange is not None and i == end - 1:
                exchange.close(2 * (end - first_split))
            boundary = self._stage_boundary(i)
            following = layers[i + 1] if i + 1 < end else None
            if boundary:
                if i + 1 == end and self._v41_leaves_inside:
                    if edges is not None:
                        hidden, pre = edges.close_as_inside(
                            y, hidden, ffn_mix, layer.ffn_norm.weight
                        )
                    else:
                        _expand_as_inside(y, hidden, ffn_mix, layer.ffn_norm.weight)
                elif edges is not None:
                    hidden, pre = edges.close(y, hidden, ffn_mix)
                elif rows is not None:
                    hidden, pre = rows.finish(y, hidden, ffn_mix)
                else:
                    hidden = expand_hc(y, hidden, ffn_mix[1], ffn_mix[2], inplace=True)
                state = None
                handed = self._hand_off(i, hidden, pre, edges)
                if handed is not None:
                    return handed
            elif following is not None and following.engram is None:
                inputs, mix = transition(
                    hidden,
                    y,
                    ffn_mix[1],
                    ffn_mix[2],
                    pre,
                    following.attn_norm.weight,
                    following.hc_attn_fn,
                    following.hc_attn_scale,
                    following.hc_attn_base,
                )
                state = (inputs, mix)
            elif following is not None:
                if edges is not None:
                    edges.expand(y, hidden, ffn_mix)
                else:
                    hidden = expand_hc(y, hidden, ffn_mix[1], ffn_mix[2], inplace=True)
                state = None
            else:
                if rows is not None:
                    result = rows.last(hidden, y, ffn_mix, self.norm.weight)
                else:
                    result, _ = hc_transition(
                        hidden, y, ffn_mix[1], ffn_mix[2], pre, self.norm.weight
                    )
                _tmark("end", hidden.shape[0])
                if _ATT_T["on"]:
                    _treport(hidden.shape[0])
                return result
            if halves is not None:
                done += 1
                _join_expert_writebacks()
                yield Progress(done, pieces)
        raise AssertionError("V4.1 fused forward requires at least one layer")

    def _prefill_skipped(self, hidden, auxiliary, first, pre=None):
        """A skipped prefill step (VLLM_V41_PREFILL_SKIP_ROWS) from layer
        ``first`` on: zero the window rings of the skipped layers (the next
        executed chunk reads zeros before its start, never stale rows), and
        return zero rows for the hidden output and the aux taps not taken.
        A stage that is not the last (VLLM_V41_PP_MID_PREFILL_SKIP) returns
        the next stage's hand-off instead."""
        for i in range(max(first, self.start_layer), self.end_layer):
            ring = getattr(self.layers[i].attn, "window_ring", None)
            if ring is not None:
                ring.zero_()
        if self._v41_sends_hidden():
            return self._skipped_hand_off(hidden, pre)
        tokens, width = hidden.shape[0], hidden.shape[-1]
        for i in sorted(self.aux_hidden_state_layers):
            if first <= i < self.end_layer:
                auxiliary.append(hidden.new_zeros(tokens, width, dtype=torch.float16))
        return hidden.new_zeros(tokens, width, dtype=torch.float16)

    def _init_mid_prefill_skip(self, config):
        """VLLM_V41_PP_MID_PREFILL_SKIP=1, at construction: a stage that is not the last stops after the last KV
        source too (contract.prefill_skip_stage), and a stage whose sender may do so checks what it is handed.
        A server the switch could not act on does not start (contract.check_mid_prefill_skip)."""
        plans = v41_pipeline_plans(config)
        check_mid_prefill_skip(plans, self._v41_skip_after, skip_rows=self._v41_skip_rows)
        added = not self.stage.is_last and prefill_skip_stage(self.stage, self._v41_skip_after, True)
        self._v41_skip_eligible = self._v41_skip_eligible or added
        self._v41_prev_skips = self.stage.rank > 0 and prefill_skip_stage(
            plans[self.stage.rank - 1], self._v41_skip_after, True
        )
        if added:
            logger.info(
                "%s=1 active (stage %d of %d, TP rank %d): prefill steps ending >= %d rows before the "
                "prompt end stop after layer %d's attention on this stage too (layers %d-%d are skipped, "
                "their window rings zeroed; the hand-off carries the rows of KV source %s).",
                MID_PREFILL_SKIP_KNOB,
                self.stage.rank,
                self.stage.stages,
                get_tensor_model_parallel_rank(),
                self._v41_skip_rows,
                self._v41_skip_after,
                max(self.start_layer, self._v41_skip_after + 1),
                self.end_layer - 1,
                self.stage.export_source,
            )

    def _skipped_hand_off(self, hidden, pre):
        """The hand-off of a prompt chunk this stage stopped early on (VLLM_V41_PP_MID_PREFILL_SKIP).

        The next stage skips the chunk too: of this hand-off it reads the rows of the KV source it mirrors
        (_send_extras: the source's attention ran) and nothing else. The residual goes out as it stands, in the
        schema's shape and type, with no new allocation; the collapse weights go out as NaN, the mark by which a
        stage that would compute these rows refuses them (_handed_residual).
        """
        if self.tail_engram is not None:
            raise RuntimeError(
                f"{MID_PREFILL_SKIP_KNOB}: this stage applies layer {self.stage.tail_engram}'s Engram for the next "
                "stage at the end of its forward; it cannot stop early on a skipped chunk"
            )
        if pre is None or hidden.dtype != torch.float32 or pre.dtype != torch.float32:
            raise RuntimeError(
                f"{MID_PREFILL_SKIP_KNOB}: a skipped chunk's hand-off needs the FP32 residual and collapse "
                f"weights (got {hidden.dtype} and {None if pre is None else pre.dtype})"
            )
        # Under VLLM_V41_SKIP_SPLIT ``pre`` holds this rank's rows only.
        mark = pre.new_full((hidden.shape[0], *pre.shape[1:]), float("nan"))
        tensors = {"hidden": hidden, "pre": mark}
        tensors.update(self._send_extras(hidden.shape[0], hidden.device))
        if tuple(tensors) != self.stage.sends:
            raise RuntimeError(
                f"V4.1 hand-off keys {tuple(tensors)} of a skipped chunk differ from the stage plan's "
                f"{self.stage.sends}"
            )
        # Only this return establishes that the forward really stopped. Do
        # not infer it from a prompt's size or position on another worker.
        import os

        if os.environ.get("VLLM_V41_PP_SKIP_RESIDUAL") == "1":
            from vllm.v1.worker.gpu.v41_pp_handoff import SkippedPrompt

            return SkippedPrompt(tensors)
        return IntermediateTensors(tensors)

    def _handed_residual(self, intermediate_tensors, tokens):
        """The previous stage's expanded residual and the collapse weights of its last FFN.

        VLLM_V41_PP_MID_PREFILL_SKIP: the stage before may have stopped early on this chunk (its collapse weights
        are NaN then). That is right only if this stage skips the chunk as well; a stage about to compute it
        refuses. One read of one value, on prompt-sized forwards of a stage whose sender can skip, and only with
        the switch on (a decode step is never skipped: 8 rows or fewer are not looked at).
        VLLM_V41_PP_RUN_AHEAD: the hand-off's header has said whether the sender stopped, so nothing is read.
        """
        hidden, pre = intermediate_tensors["hidden"], intermediate_tensors["pre"]
        said = (
            intermediate_tensors.sender_stopped
            if isinstance(intermediate_tensors, HandedTensors)
            else None
        )
        if (
            _MID_PREFILL_SKIP
            and self._v41_prev_skips
            and self._v41_skip_layer is None
            and tokens > 8
            and self._v41_has_metadata
            and not torch.cuda.is_current_stream_capturing()
            and (bool(torch.isnan(pre[0, 0])) if said is None else said)
        ):
            raise RuntimeError(
                f"{MID_PREFILL_SKIP_KNOB}: the stage before stopped after layer {self._v41_skip_after} on a "
                f"prompt chunk of {tokens} rows that this stage (layers {self.start_layer}-"
                f"{self.end_layer - 1}) is about to compute: the stages disagree about which chunk is skipped"
            )
        return hidden, pre

    def prefill_skip_bind(self, skip):
        """The runner, around one forward: whether this step is a skipped
        prefill step (prefill_skip.skip_step); False unbinds."""
        if (
            skip
            and self._v41_skip_eligible
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._v41_skip_layer = self._v41_skip_after
            self._v41_skip_steps += 1
            if self._v41_skip_steps == 1 and get_tensor_model_parallel_rank() == 0:
                logger.info(
                    "%s: first skipped prefill step (layers > %d).",
                    prefill_skip.KNOB,
                    self._v41_skip_after,
                )
        else:
            self._v41_skip_layer = None

    def _ratio2_states(self):
        for i in range(self.start_layer, self.end_layer):
            compressor = getattr(self.layers[i].attn, "compressor", None)
            if compressor is not None and compressor.ratio == 2:
                yield compressor.state

    def commit(self, accepted_counts):
        """Sampled-count commit (the runner, after sampling)."""
        if not self.stage.commits:
            return  # this stage holds no committed state
        if self.stage_commit is not None and not self.stage_commit.take_sampled():
            return  # this stage already committed the forward (a prefill)
        self._commit(accepted_counts)

    def _commit(self, accepted_counts):
        selected = torch.where(
            self.pending_prefill, self.pending_length, accepted_counts.to(torch.int64)
        )
        if self.stage.is_first:
            # The Engram hash history lives on the first stage only.
            assert self.hash_state is not None
            self.hash_state.commit(selected)
        for state in self._ratio2_states():
            state.commit(selected)

    def pp_after_forward(self, req_ids, num_computed, num_prompt):
        """A first PP stage that is not the last, after each forward."""
        if self.stage_commit is None:
            return
        if len(req_ids) > 1:
            # A multi-request step: each request's protocol, slot bound.
            for i, slot in enumerate(self._group_slots(len(req_ids))):
                self.v41_slots.bind(slot)
                self.pp_after_forward(
                    req_ids[i : i + 1], num_computed[i : i + 1], num_prompt[i : i + 1]
                )
            return
        if self.stage_commit.after_forward(req_ids, num_computed, num_prompt):
            self._commit(self.pending_length)

    def pp_before_forward(self, req_ids, num_computed):
        """A first PP stage that is not the last, before each forward."""
        if self.stage_commit is None:
            return
        if len(req_ids) > 1:
            for i, slot in enumerate(self._group_slots(len(req_ids))):
                self.v41_slots.bind(slot)
                self.pp_before_forward(req_ids[i : i + 1], num_computed[i : i + 1])
            return
        count = self.stage_commit.before_forward(req_ids, num_computed)
        if count is not None:
            self._commit(self.stage_commit_count.fill_(count))

    def _group_slots(self, count):
        plan = self.v41_plan
        if self.v41_slots is None or plan is None or len(plan.slots) != count:
            raise RuntimeError(
                f"V4.1: {count} requests in one step need VLLM_V41_MULTI_ROWS=1 "
                f"and the step's plan (slots), got {plan}"
            )
        return plan.slots

    def commit_group(self, rows, accepted_counts):
        """Sampled-count commit of several requests (a multi-request step or
        its delayed PP receive): for each (slot, row), that slot bound and
        accepted_counts[row] committed as one request's commit."""
        if self.v41_slots is None or not rows:
            raise RuntimeError(f"V4.1 group commit: rows {rows} without slots")
        for slot, row in rows:
            if not 0 <= row < accepted_counts.shape[0]:
                raise RuntimeError(
                    f"V4.1 group commit: row {row} of {accepted_counts.shape[0]}"
                )
            self.v41_slots.bind(slot)
            self.commit(accepted_counts[row : row + 1])

    def restore_prefix(self, cached, prompt_ids):
        """Rewind per-sequence device state to a same-session prefix hit.

        The scheduler only admits hits that continue the last executed
        sequence at an even position inside the window rings' reach, so the
        rings need no rewind. The Engram hash history is the first stage's;
        the ratio-2 compressor states are rewound on the stage that holds
        them.
        """
        assert cached % 2 == 0
        shared = getattr(self, "_v41_shared", None)
        if not getattr(self, "_v41_restore_logged", False):
            self._v41_restore_logged = True
            logger.info(
                "V4.1 restore_prefix: first session hit at %d (stage layers %d-%d, "
                "packed store %s, VLLM_V41_HOT_REFILL=%s)",
                cached,
                self.start_layer,
                self.end_layer,
                shared is not None and shared.store is not None,
                envs.VLLM_V41_HOT_REFILL,
            )
        if self.stage_commit is not None:
            self.stage_commit.reset()
        # 1Cat #1341: past the hot ring's size, the previous request's rows past
        # the hit (answer + rejected drafts) sit in slots readers treat as
        # current. Every PP stage has its own packed store, so refill on each.
        if (
            envs.VLLM_V41_HOT_REFILL == "1"
            and shared is not None
            and shared.store is not None
        ):
            copied = shared.store.refill_hot(cached)
            if not getattr(self, "_v41_hot_refill_logged", False):
                self._v41_hot_refill_logged = True
                logger.info(
                    "VLLM_V41_HOT_REFILL=1 active: session hit at %d refilled "
                    "%d hot rows (stage layers %d-%d)",
                    cached,
                    copied,
                    self.start_layer,
                    self.end_layer,
                )
        if self.stage.is_first:
            assert self.hash_state is not None
            device = self.hash_state.history.device
            tail = [prompt_ids[i] if i >= 0 else -1 for i in range(cached - 3, cached)]
            ids = torch.tensor(
                [max(t, 0) for t in tail], dtype=torch.long, device=device
            )
            mapped = self.hash_state.token_map[ids].long()
            mapped = torch.where(
                torch.tensor([t >= 0 for t in tail], device=device), mapped, -1
            )
            self.hash_state.history[:3].copy_(mapped)
            self.hash_state.history[3] = cached
            self.hash_state.metadata[2] = 0
        # The ratio-2 states of this stage's own KV sources (none on a stage
        # without them: the loop is empty).
        for state in self._ratio2_states():
            # Even positions start a new pair: the partial row is unused.
            state.partial.zero_()
            state.position.fill_(cached)
            state.metadata[2] = 0

    def output_budget(self, max_tokens, prompt_tokens):
        # CPU request lists can contain optimistic placeholders under async
        # scheduling. Corrected input positions are authoritative on device.
        before = torch.where(
            self.pending_prefill,
            self.pending_position + self.pending_length,
            self.pending_position + 1,
        )
        before = (before - prompt_tokens).clamp_min(0)
        return (max_tokens - before).clamp_min(0)


class DeepseekV41ForCausalLM(nn.Module, SupportsEagle3, SupportsPP):
    v41_multi_seq_slots = 0

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        c = self.config = vllm_config.model_config.hf_text_config
        p, s = vllm_config.parallel_config, vllm_config.scheduler_config
        v41_multi_seq = multi_seq_requested() and multi_seq_decision(vllm_config)[0]
        if (
            not current_platform.is_cuda()
            or not current_platform.is_device_capability(70)
            or vllm_config.model_config.dtype != torch.float16
            or get_tensor_model_parallel_world_size() != 4
            or p.pipeline_parallel_size not in (1, 2, 3, 5)
            or p.data_parallel_size != 1
            or p.enable_expert_parallel
            or (
                not 1 <= s.max_num_seqs <= MAX_SLOTS
                if v41_multi_seq
                else s.max_num_seqs != 1
            )
            or (s.async_scheduling and envs.VLLM_V41_ASYNC != "1")
            or s.max_num_batched_tokens > 16384
            or vllm_config.model_config.max_model_len
            > (524288 if _PACKED_KV else 16384)
            or (
                vllm_config.cache_config.enable_prefix_caching
                and envs.VLLM_V41_SESSION_PREFIX != "1"
            )
        ):
            raise ValueError(
                "V4.1 first version requires SM70 FP16 TP4 (PP 1, 2 or 3), one "
                "request, <=16K, chunks <=16384, synchronous scheduling, no "
                "prefix caching"
            )
        if (
            c.model_type != "deepseek_v41_text"
            or (
                c.hidden_size,
                c.num_hidden_layers,
                c.n_routed_experts,
                c.moe_intermediate_size,
                c.num_experts_per_tok,
            )
            != (5120, 40, 384, 2304, 6)
            or tuple(c.kv_source_layer_ids) != (2, 8, 14, 20)
            or tuple(c.index_source_layer_ids) != (2, 8, 14, 20, 24, 28, 32, 36)
            or c.hc_mult != 4
            or c.swiglu_limit != 10
            or c.index_topk != 512
            or tuple(c.engram_layer_ids) != (1, 14)
            or not (vllm_config.load_config.model_loader_extra_config or {}).get(
                "engram_path"
            )
            or vllm_config.quant_config.get_name() != "gguf"
        ):
            raise ValueError(
                "V4.1 GGUF text architecture or explicit Engram sidecar is missing"
            )
        validate_runtime_geometry(c)
        policy = vllm_config.kernel_config.sm70_gguf
        if policy.dense_storage != "original" or policy.prefill_min_m != 1:  # noqa: SIM102
            raise ValueError(
                "V4.1 requires original dense storage and prefill_min_m=1 "
                "for bounded FP16 dense GEMMs; MMVQ is outside this profile"
            )
        self.model = DeepseekV41Model(vllm_config, maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                c.vocab_size,
                c.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(c.vocab_size)
        if v41_multi_seq:
            self.v41_multi_seq_slots = s.max_num_seqs

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        if intermediate_tensors is None:
            return self.model(input_ids, positions, inputs_embeds)
        return self.model(
            input_ids,
            positions,
            inputs_embeds,
            intermediate_tensors=intermediate_tensors,
        )

    def forward_parts(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None,
        *, halves: bool,
    ):
        """``forward`` with places to stop (DeepseekV41Model.parts)."""
        return self.model.parts(
            input_ids, positions, inputs_embeds, intermediate_tensors, halves
        )

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # The PP hand-off is the FP32 four-stream HC residual plus the
        # collapse weights of the last stage-1 FFN (``pre``), whatever the
        # model dtype: FP16 cannot carry the residual range (see forward).
        # A stage of the three-stage layout also receives what its plan
        # names (contract.StagePlan.receives): the FP16 rows of the KV source
        # it mirrors. The runner
        # copies every key of this schema from the received dict.
        del dtype
        tensors = {
            "hidden": torch.zeros(
                (batch_size, 4, self.config.hidden_size),
                dtype=torch.float32,
                device=device,
            ),
            "pre": torch.zeros((batch_size, 4), dtype=torch.float32, device=device),
        }
        widths = {
            "kv_rows": KV_ROW_WIDTH,
            "index_keys": INDEX_KEY_WIDTH,
        }
        for key in self.model.stage.receives[2:]:
            tensors[key] = (
                torch.zeros((batch_size, ENGRAM_ROW_WORDS), dtype=torch.int32, device=device)
                if key == "engram_rows"
                else torch.zeros(
                    (batch_size, widths[key]), dtype=torch.float16, device=device
                )
            )
        return IntermediateTensors(tensors)

    def compute_logits(self, hidden_states):
        step = multi_rows.current()
        if step is not None and hidden_states.shape[0] > 8:
            # A multi-request step: each request's rows alone (the LM head's
            # small-M path holds <= 8 rows; its bytes depend on the grouping).
            if hidden_states.shape[0] != step.total:
                raise RuntimeError(
                    f"V4.1 logits for {hidden_states.shape[0]} rows in step {step}"
                )
            bounds = step.bounds()
            return torch.cat(
                [
                    self.logits_processor(
                        self.lm_head, hidden_states[bounds[i] : bounds[i + 1]]
                    )
                    for i in range(len(step.rows))
                ]
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def local_vocab(self) -> tuple[int, int] | None:
        """(start, n): this rank's vocabulary shard as ``compute_logits``
        lays it out (gathered columns [start, start + n) are token ids
        [start, start + n)), or None when the gathered logits are more than
        the shards side by side (scale, soft cap, added vocabulary, an empty
        shard) and only the gathered path is exact. Every check is the same
        on every TP rank, so the ranks agree and their collectives pair up."""
        head, proc = self.lm_head, self.logits_processor
        if isinstance(head, PPMissingLayer) or proc.logits_as_input:
            return None
        if proc.scale != 1.0 or proc.soft_cap is not None:
            return None
        if getattr(head, "bias", None) is not None:  # local_logits passes bias=None
            return None
        vocab, per_rank = proc.org_vocab_size, head.num_embeddings_per_partition
        if head.num_added_embeddings or vocab != head.org_vocab_size:
            return None
        tp = get_tensor_model_parallel_world_size()
        if vocab <= (tp - 1) * per_rank or vocab >= 1 << 24:  # ids exact in FP32
            return None
        si = head.shard_indices
        start = get_tensor_model_parallel_rank() * per_rank
        # Padding sits only after the last real token (asserted, not assumed).
        assert si.org_vocab_start_index == si.padded_org_vocab_start_index == start
        return start, min(si.num_org_elements, vocab - start)

    def local_logits(self, hidden_states, n: int):
        """This rank's [rows, n] shard of ``compute_logits`` (no all-gather):
        the same head call, so the values are the gathered ones bit for bit."""
        step = multi_rows.current()
        if step is not None and hidden_states.shape[0] > 8:
            # A multi-request step: each request's rows alone (as
            # compute_logits).
            if hidden_states.shape[0] != step.total:
                raise RuntimeError(
                    f"V4.1 local logits for {hidden_states.shape[0]} rows in {step}"
                )
            bounds = step.bounds()
            return torch.cat(
                [
                    self.local_logits(hidden_states[b0:b1], n)
                    for b0, b1 in zip(bounds[:-1], bounds[1:])
                ]
            )
        logits = self.lm_head.quant_method.apply(self.lm_head, hidden_states, bias=None)
        return logits[:, :n]

    def stage_keeps_weight(self, name: str) -> bool:
        """The loader asks before it reads a tensor's payload (GGUF loader,
        _stage_weights_map): contract.stage_keeps_weight for this stage."""
        return stage_keeps_weight(self.model.stage, name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stage = self.model.stage
        loaded = AutoWeightsLoader(self).load_weights(weights)
        tail = self.model.tail_engram
        if tail is not None:
            # Layer L's Engram is applied on this stage: every one of its
            # weights must have arrived (under its checkpoint name).
            sizes = {
                f"model.layers.{stage.tail_engram}.engram.{name}": parameter
                for name, parameter in tail.named_parameters()
            }
            if not sizes or set(sizes) - loaded:
                raise ValueError(
                    f"V4.1 stage {stage.rank}: the Engram of layer {stage.tail_engram} "
                    f"was not loaded: {sorted(set(sizes) - loaded) or 'it has no parameters'}"
                )
            logger.info(
                "V4.1 stage %d applies the Engram of layer %d at its end (the next "
                "stage's first layer): weights as loaded %.1f MiB on this card (%s)",
                stage.rank,
                stage.tail_engram,
                sum(p.numel() * p.element_size() for p in sizes.values()) / 2**20,
                ", ".join(
                    f"{name.rsplit('engram.', 1)[1]} {p.numel() * p.element_size()} B"
                    for name, p in sorted(sizes.items())
                ),
            )
        if not stage.holds_embedding:
            logger.info(
                "V4.1 stage %d holds no token embedding (tokens enter on the first "
                "stage, the drafter runs on the last).",
                stage.rank,
            )
        return loaded

    def prepare_loaded_linear_weights(self):
        if envs.VLLM_V41_GATE_BF16 == "1":
            for module in self.modules():
                if isinstance(module, V41Gate):
                    narrow = module.weight.data.to(torch.bfloat16)
                    # Only when exact: routes stay those of the FP32 gate.
                    if torch.equal(narrow.float(), module.weight.data):
                        module.weight.data = narrow
        dense_tm.prepare(self.model)
        if not isinstance(self.lm_head, PPMissingLayer):
            dense_tm.attach_lm_head(self.lm_head)
        self.model.prepare_postload()
        if envs.VLLM_V41_SETTLE6 or envs.VLLM_V41_ATTEND6 or envs.VLLM_V41_SPLIT_QKV6 or envs.VLLM_V41_ROUTE4:
            six_rows.prepare(self.model.layers[self.model.start_layer].attn_norm.weight.device)
        if self.v41_multi_seq_slots:
            self.model.v41_init_slots(self.v41_multi_seq_slots)

    def v41_bind_slot(self, slot, new_sequence=False):
        """VLLM_V41_MULTI_SEQ: point the model's per-request state at slot.
        new_sequence: the step starts a sequence at position 0 there."""
        self.model.v41_bind_slot(slot, new_sequence)

    def commit_speculative_state(self, accepted_counts):
        self.model.commit(accepted_counts)

    def commit_group(self, rows, accepted_counts):
        self.model.commit_group(rows, accepted_counts)

    def pp_after_forward(self, req_ids, num_computed, num_prompt):
        self.model.pp_after_forward(req_ids, num_computed, num_prompt)

    def pp_before_forward(self, req_ids, num_computed):
        self.model.pp_before_forward(req_ids, num_computed)

    def restore_prefix(self, cached, prompt_ids):
        self.model.restore_prefix(cached, prompt_ids)

    def prefill_skip_bind(self, skip):
        self.model.prefill_skip_bind(skip)

    def stateful_output_budget(self, max_tokens, prompt_tokens):
        return self.model.output_budget(max_tokens, prompt_tokens)

    def get_eagle3_default_aux_hidden_state_layers(self):
        return tuple(self.config.dspark_target_layer_ids)
