# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two launches of a target layer in a six-row round (v41dk23 settle6.cu and attend6.cu).

VLLM_V41_SETTLE6=1: from the experts to the next half of a layer. After the experts there are otherwise four launches: the sum
of a row's six routes, its cast to FP16, the four-card sum with the first part of the
hyper-connection mix (PUSH_HC6), and hc6_finish, which reads the residual and the sum again.
settle6 forms the routes' sum in the warps that send it to the other cards, and finishes the
mix with what is still in its registers. Every output has the same bits.

The attention half of a layer keeps PUSH_HC6 and hc6_finish: there settle6 has nothing to sum
first and gains nothing. Both use PUSH_HC6's mailboxes and count their turns there.
VLLM_V41_SLIM_SETTLE6=1 gives both halves to v41slims.so instead: one program of 24 KB for the
three of 80, so that more of a layer stays in the 128 KB of program a compute unit keeps.

VLLM_V41_ATTEND6=1: a layer's attention from the rotated queries to the rounded output that
wo_a reads. Otherwise there are five launches: the row's 640 keys gathered as FP16, the scores, the
softmax, the weighted sum, and the turn back with the FP8 rounding and the ring insert. Here
the packed keys are read where they lie. Same bits. It takes the layers with a window ring and
512 chosen keys; the others keep their launches. VLLM_V41_SLIM_ATTEND6=1 takes the same launch
from v41slima.so, in half the program code.

VLLM_V41_SPLIT_QKV6=1: the query projection and its norm. All four cards of a stage make the same
1,792 columns; here each makes a quarter and writes it to the other three (v41split.so).

VLLM_V41_ROUTE4=1: from an expert layer's input to its experts' work plan: the router's scores, a
quarter of the experts on each card, each row's six, and the 36 routes in their experts' order
(v41route4.so). One launch for three, and everything after it waits for it.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41_push_hc6 import Mix, Projection, PushHC6
    from vllm.model_executor.kernels.v41route4_bind import Routes
    from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import NativeV41Moe
    from vllm.models.deepseek_v41.dense_tm import SmallM
    from vllm.models.deepseek_v41.model import V41MoE

logger = init_logger(__name__)

ROWS, TOP, HIDDEN, HEADS = 6, 6, 5120, 16
# The launches that settle6 stands for: their settings decide the bytes.
_NEEDS = ("VLLM_V41_PUSH_HC6", "VLLM_V41_HC6_PARTS", "VLLM_V41_HC6_FINISH")
_ROUTE_NEEDS = ("VLLM_V41_SETTLE6", "VLLM_V41_GATE6", "VLLM_V41_ROUTE6", "VLLM_V41_GROUP6")
_ATTEND_NEEDS = ("VLLM_V41_TILE_KV6", "VLLM_V41_ATTN_POST_DECODE", "VLLM_V41_STEP_ROPE")


class RoutedRows(NamedTuple):
    """The expert half before any sum."""

    routed: Tensor  # FP16 [36, 5120]
    weights: Tensor  # FP32 [6, 6]
    shared: Tensor  # FP16 [6, 5120], the shared expert


# settle6's partial sums, and per pair of rows how many blocks have written theirs.
_work: tuple[Tensor, Tensor] | None = None
# The four cards' mailboxes of the split projection, and this card's place among them.
_boxes: tuple[tuple[int, ...], int] | None = None
# The four cards' mailboxes of the router, this card's place among them, and the launch's own work space.
_router: tuple[tuple[int, ...], int, tuple[Tensor, Tensor]] | None = None
# attend6's scores, and per row how many blocks have written theirs.
_scores: tuple[Tensor, Tensor] | None = None


def prepare(device: torch.device) -> None:
    """After the weights, before any capture: a graph does not run while it is captured, so
    counters made there would hold anything until that one graph's first replay."""
    global _work, _scores, _boxes, _router
    for name, on, needs in (
        ("VLLM_V41_SETTLE6", envs.VLLM_V41_SETTLE6, _NEEDS),
        ("VLLM_V41_ATTEND6", envs.VLLM_V41_ATTEND6, _ATTEND_NEEDS),
        ("VLLM_V41_SLIM_ATTEND6", envs.VLLM_V41_SLIM_ATTEND6, ("VLLM_V41_ATTEND6",)),
        ("VLLM_V41_SLIM_SETTLE6", envs.VLLM_V41_SLIM_SETTLE6, ("VLLM_V41_SETTLE6",)),
        ("VLLM_V41_SPLIT_QKV6", envs.VLLM_V41_SPLIT_QKV6, ("VLLM_V41_QKV6",)),
        ("VLLM_V41_ROUTE4", envs.VLLM_V41_ROUTE4, _ROUTE_NEEDS),
    ):
        missing = [n for n in needs if on and not getattr(envs, n)]
        if missing:
            raise ValueError(f"{name} needs {', '.join(missing)}")
        if on:
            logger.info("%s=1 active", name)
    if torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("V4.1's six-row launches need SM70")
    from .draft_chain import ops

    ops()  # loads the library; a missing or altered one fails the boot
    if envs.VLLM_V41_SETTLE6:
        _work = (
            torch.empty(ROWS, 20, 26, dtype=torch.float32, device=device),
            torch.zeros(ROWS // 2, dtype=torch.int32, device=device),
        )
    if envs.VLLM_V41_SLIM_ATTEND6:
        from vllm.model_executor.kernels import v41slima_bind

        v41slima_bind._library()  # a missing or changed library stops the boot
    if envs.VLLM_V41_SLIM_SETTLE6:
        from vllm.model_executor.kernels import v41slims_bind

        v41slims_bind._library()
    if envs.VLLM_V41_SPLIT_QKV6:
        from vllm.distributed import get_tp_group

        group = get_tp_group().device_communicator.ca_comm
        if group is None or group.disabled or group.split_qkv6 is None:
            raise RuntimeError("VLLM_V41_SPLIT_QKV6 needs the four-card push and its mailboxes")
        _boxes = group.split_qkv6, group.rank
    if envs.VLLM_V41_ROUTE4:
        from vllm.distributed import get_tp_group
        from vllm.model_executor.kernels.v41route4_bind import new_work
        from vllm.models.deepseek_v41 import model

        # What route_topk reads for itself, and what looks at the scores that no longer leave the launch.
        wrong = [f"{n} not {v}" for n, v in (("VLLM_V41_ROUTE_FAST", "1"), ("VLLM_V41_ROUTE_WARPS", "4")) if os.getenv(n) != v]
        wrong += [n for n, on in (("VLLM_V41_PRED_STATS", model._PRED_STATS), ("VLLM_V41_SKIP_SUBST", model._SKIP_SUBST)) if on]
        if wrong:
            raise ValueError(f"VLLM_V41_ROUTE4 cannot run with {', '.join(wrong)}")
        group = get_tp_group().device_communicator.ca_comm
        if group is None or group.disabled or group.route4 is None:
            raise RuntimeError("VLLM_V41_ROUTE4 needs the four-card push and its mailboxes")
        _router = group.route4, group.rank, new_work(device)
    if envs.VLLM_V41_ATTEND6:
        _scores = (
            torch.empty(ROWS, HEADS, 640, dtype=torch.float32, device=device),
            torch.zeros(ROWS, dtype=torch.int32, device=device),
        )


def project(runner: SmallM, x: Tensor, norm: Tensor, eps: float) -> tuple[Tensor, Tensor] | None:
    """wq_a with its norm, and wkv, for the six rows of a target's graph; None: the caller's own launches.

    The mailbox holds one launch at a time: the four-card sum after every layer's attention keeps
    two of them apart. Only a captured graph runs on all four cards alike."""
    if x.shape != (ROWS, HIDDEN) or not torch.cuda.is_current_stream_capturing():
        return None
    if _boxes is None or runner.role != "qkv" or not runner.dense6:
        raise RuntimeError("VLLM_V41_SPLIT_QKV6 runs after prepare, on Q8 wq_a and wkv in four chains")
    from vllm.model_executor.kernels.v41split_bind import qkv6

    out = tuple(torch.empty(ROWS, width, dtype=torch.float16, device=x.device) for width in runner.widths)
    qkv6(*_boxes, x.contiguous(), runner.codes, runner.scale, norm, eps, out)
    return out


def route(ffn: V41MoE, native: NativeV41Moe, x: Tensor) -> Routes:
    """Each row's six experts, their weights and the plan of the experts' launches.

    The mailbox holds one launch at a time: the four-card sum after every layer's experts keeps two
    of them apart. Only a captured graph runs on all four cards alike."""
    from vllm.model_executor.kernels.v41route4_bind import Live, empty_routes, route6
    from vllm.models.deepseek_v41.expert_topp import active_rule

    if _router is None or not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("VLLM_V41_ROUTE4 runs in the target's graphs, after prepare")
    if ffn.scale != 1.5 or ffn.gate.temperature != 1.0 or ffn.experts.top_k != TOP or active_rule(ffn, ROWS) is not None or native.cold is not None:
        raise ValueError("VLLM_V41_ROUTE4: six experts, weights times 1.5, no temperature, no pruned routes, every expert on the card")
    boxes, rank, work = _router
    live = None if ffn.live is None else Live(ffn.live.input_ids, ffn.live.drafts, ffn.live.dead)
    out = empty_routes(x.device)
    route6(boxes, rank, x.contiguous(), ffn.gate.weight, ffn.gate.bias, live, native.slot_of_expert, work, out)
    return out


def partials(ffn: V41MoE, x: Tensor) -> RoutedRows:
    """forward_partials with the routes' sum left to settle."""
    native = ffn.experts.quant_method.native_moe
    if x.shape != (ROWS, HIDDEN) or native is None or native.warm is not None:
        raise ValueError("VLLM_V41_SETTLE6 needs six rows and every expert on the card")
    ffn.routed = native.planned = route(ffn, native, x) if envs.VLLM_V41_ROUTE4 else None
    native.keep_routes = True
    try:
        # With its own router the scores never leave the launch; the runner only hands them on to _route.
        routed, shared = ffn.experts.forward_partials(x, ffn.gate(x) if ffn.routed is None else ffn.routed.weights)
    finally:
        native.keep_routes = False
        ffn.routed = native.planned = None
    weights, native.kept = native.kept, None
    if weights is None or shared is None:
        raise RuntimeError("VLLM_V41_SETTLE6: the experts gave no routes or no shared part")
    return RoutedRows(routed, weights, shared)


def settle(
    push: PushHC6, residual: Tensor, projection: Projection | RoutedRows, post: Tensor, comb: Tensor,
    collapse: Tensor, norm: Tensor, fn: Tensor, scale: Tensor, base: Tensor,
) -> tuple[Tensor, Mix]:
    """PushHC6.transition; after the experts, and with SLIM_SETTLE6 after the attention too, in one launch."""
    routed = isinstance(projection, RoutedRows)
    if not routed and not envs.VLLM_V41_SLIM_SETTLE6:
        return push.transition(residual, projection, post, comb, collapse, norm, fn, scale, base)
    if not routed and not isinstance(projection, Tensor):
        raise ValueError("VLLM_V41_SLIM_SETTLE6: after the attention one projection, not a pair")
    if _work is None or not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("VLLM_V41_SETTLE6 runs in the target's graphs, after prepare")
    out = torch.empty(ROWS, HIDDEN, dtype=torch.float16, device=push.device)
    mix = torch.empty_like(collapse), torch.empty_like(post), torch.empty_like(comb)
    if envs.VLLM_V41_SLIM_SETTLE6:
        from vllm.model_executor.kernels.v41slims_bind import settle6

        x, routes = (projection.shared, (projection.routed, projection.weights)) if routed else (projection, None)
        settle6(push.peers, push.rank, x, routes, residual, post, comb, fn, collapse, norm, scale, base, out, *mix, *_work)
        return out, mix
    torch.ops.v41dk23.settle6(
        push.peers, push.rank, projection.shared, projection.routed, projection.weights, residual,
        post, comb, fn, collapse, norm, scale, base, out, *mix, *_work,
    )
    return out, mix


def attend(
    query: Tensor, positions: Tensor, valid: Tensor, sink: Tensor, angles: Tensor | None,
    arguments: dict[str, Any],
) -> Tensor | None:
    """attend_paged_latents' arguments -> FP16 [6, 16, 512] as attn_post leaves it, the rows' own
    keys in the ring. None: not six rows, no ring, or no chosen keys; the caller goes on."""
    if query.shape != (ROWS, HEADS, 512) or not {"packed", "window_ring"} <= arguments.keys():
        return None
    store, source = arguments["packed"]
    if _scores is None or angles is None or not store.direct_decode:
        raise RuntimeError("VLLM_V41_ATTEND6 needs prepare, the step's angles and every key on the card")
    out = torch.empty_like(query)
    if envs.VLLM_V41_SLIM_ATTEND6:
        from vllm.model_executor.kernels.v41slima_bind import attend6
    else:
        attend6 = torch.ops.v41dk23.attend6
    attend6(
        query, arguments["window_ring"], arguments["window_values"], positions, valid,
        arguments["topk"], store.hot[source], sink, angles, arguments["ratio"], True, *_scores, out,
    )
    return out
