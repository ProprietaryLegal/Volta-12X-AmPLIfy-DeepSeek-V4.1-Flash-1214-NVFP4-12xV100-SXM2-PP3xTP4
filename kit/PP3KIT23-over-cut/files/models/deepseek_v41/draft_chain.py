# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_CHAIN=1: the drafter's three layers on their own SM70 kernels.

The drafter guesses five tokens; the target checks every one. So its rounding decides how
many guesses are kept and never which token is written. The chain keeps the model's
arithmetic (FP16 operands, FP32 sums, FP32 residual, the same QDQ and rotation) and changes
how it is launched:

* block-FP8 matrices on tensor cores from their own bytes (dense8), several a launch;
* one window attention over the 128 + 5 keys that all rows and heads share;
* the target's expert kernels at fifteen routes, the router beside the shared expert;
* one launch for the four-card sum and the hyper-connection mix (mailboxes in shared
  memory, after PUSH_HC6), one for the next half's input.

Five rows, TP4, SM70. Prompt rows and context keys keep the code they had.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch import Tensor, nn

from vllm.logger import init_logger
from vllm.models.deepseek_v41.draft_pack import pack_dense8, pack_experts

logger = init_logger(__name__)

ROWS = 5
ROUTES = 3 * ROWS
HIDDEN = 5120
INNER = 576
CHUNKS = 80
MAILBOX_BYTES = CHUNKS * 4 + 2 * 4 * ROWS * HIDDEN * 4
Packed = tuple[Tensor, Tensor]
Experts = tuple[Tensor, Tensor, Tensor]


@cache
def ops():
    """Load the library once. A missing or altered file fails the boot."""
    import vllm.model_executor.kernels as kernels

    path = Path(kernels.__file__).with_name("v41dk23_ops.so")
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"V4.1 draft chain: library digest mismatch at {path}")
    torch.ops.load_library(str(path))
    return torch.ops.v41dk23


def pack_layer_experts(layer: nn.Module) -> None:
    """Before the generic conversion: this layer's experts in the chain's order."""
    layer.v41_draft_up = pack_experts(layer.w13_weight.data, layer.w13_weight_scale.data)
    layer.v41_draft_down = pack_experts(layer.w2_weight.data, layer.w2_weight_scale.data)


def is_draft_layer(layer: nn.Module) -> bool:
    return (int(layer.global_num_experts), int(layer.top_k)) == (128, 3)


def _linear(module: nn.Module) -> Packed:
    return pack_dense8(module.weight.data, module.weight_scale_inv.data)


@dataclass(frozen=True)
class Mix:
    """One half's hyper-connection coefficients and the norm of its input."""

    fn: Tensor
    scale: Tensor
    base: Tensor
    norm: Tensor

    @classmethod
    def of(cls, block: nn.Module, half: str) -> Mix:
        fn, scale, base = (getattr(block, f"hc_{half}_{k}").data for k in ("fn", "scale", "base"))
        return cls(fn, scale, base, getattr(block, f"{half}_norm").weight.data)


@dataclass(frozen=True)
class Layer:
    attn: Mix
    ffn: Mix
    wq_a: Packed
    wkv: Packed
    wq_b: Packed
    wo_a: tuple[Packed, Packed]
    wo_b: Packed
    q_norm: Tensor
    kv_norm: Tensor
    sink: Tensor
    gate: Tensor
    bias: Tensor
    shared_up: tuple[Packed, Packed]
    shared_down: Packed
    up: Experts
    down: Experts
    window: nn.Module

    @classmethod
    def of(cls, block: nn.Module) -> Layer:
        a, f = block.attn, block.ffn
        if a.heads != 16 or a.groups != 2:
            raise ValueError(f"V4.1 draft chain: {a.heads} heads in {a.groups} groups")
        if f.scale != 1.5 or f.gate.temperature != 1.0:
            raise ValueError(f"V4.1 draft chain: router scale {f.scale}, {f.gate.temperature}")
        codes, scales = _linear(a.wo_a)
        half = len(codes) // 2
        (experts,) = (m for m in f.modules() if hasattr(m, "v41_draft_up"))
        shared = f.shared_experts
        return cls(
            Mix.of(block, "attn"),
            Mix.of(block, "ffn"),
            _linear(a.wq_a),
            _linear(a.wkv),
            _linear(a.wq_b),
            ((codes[:half], scales[:half]), (codes[half:], scales[half:])),
            _linear(a.wo_b),
            a.q_norm.weight.data,
            a.kv_norm.weight.data,
            a.attn_sink.data.contiguous(),
            f.gate.weight.data.float().contiguous(),
            f.gate.bias.data.float().contiguous(),
            (_linear(shared.gate_proj), _linear(shared.up_proj)),
            _linear(shared.down_proj),
            experts.v41_draft_up,
            experts.v41_draft_down,
            a.window_cache,
        )


@dataclass(frozen=True)
class Balance:
    """What one mix leaves for the next two steps."""

    pre: Tensor
    post: Tensor
    comb: Tensor


class DraftChain:
    """V41DraftModel.forward for one request's five rows."""

    def __init__(self, model: nn.Module, rank: int, boxes: list[int]) -> None:
        if len(boxes) != 4 or len(set(boxes)) != 4 or any(b % 16 or not b for b in boxes):
            raise ValueError("V4.1 draft chain needs four aligned shared buffers")
        self.op = ops()
        self.rank, self.boxes = rank, boxes
        self.layers = [Layer.of(block) for block in model.layers]
        self.norm, self.rope = model.norm.weight.data, model.rope
        device = self.norm.device
        self.device = device
        self.first = torch.zeros(ROWS, 4, dtype=torch.float32, device=device)
        self.first[:, 0] = 1
        self.count = torch.zeros(1, dtype=torch.int32, device=device)
        self.op.mailbox_reset(boxes[rank], MAILBOX_BYTES)

    def _new(self, *shape: int, dtype: torch.dtype = torch.float16) -> Tensor:
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _dense(self, outs: list[Tensor], xs: list[Tensor], weights: list[Packed]) -> None:
        self.op.dense8(outs, xs, [w[0] for w in weights], [w[1] for w in weights])

    def _step(self, kind: int, x: Tensor, shared: Tensor | None, residual: Tensor,
              ended: Balance, mix: Mix | None, norm: Tensor) -> tuple[Tensor, Tensor, Balance | None]:
        """Sum, mix, and the next input. mix None: the drafter's last step."""
        f32 = torch.float32
        collapsed, sums = self._new(ROWS, HIDDEN, dtype=f32), self._new(ROWS, 26, CHUNKS, dtype=f32)
        out = self._new(ROWS, HIDDEN)
        after = None if mix is None else Balance(
            self._new(ROWS, 4, dtype=f32), self._new(ROWS, 4, dtype=f32), self._new(ROWS, 4, 4, dtype=f32)
        )
        self.op.transition(
            kind, self.boxes if kind else [], self.rank, x, shared, residual,
            ended.post, ended.comb, ended.pre,
            *((None,) * 3 if mix is None else (mix.fn, mix.scale, mix.base)),
            norm, collapsed, sums, out,
            *((None,) * 3 if after is None else (after.pre, after.post, after.comb)),
        )
        return out, collapsed, after

    def _attention(self, layer: Layer, x: Tensor, positions: Tensor) -> Tensor:
        qa, kv = self._new(ROWS, 1280), self._new(ROWS, 512)
        self._dense([qa, kv], [x, x], [layer.wq_a, layer.wkv])
        qn, keys = torch.empty_like(qa), torch.empty_like(kv)
        turn = self._new(ROWS, 64, dtype=torch.float32)
        self.op.prepare(qa, kv, layer.q_norm, layer.kv_norm, positions, self.rope, qn, keys, turn)
        q, seen = self._new(ROWS, 8192), self._new(ROWS, 8192)
        self._dense([q], [qn], [layer.wq_b])
        metadata = layer.window.metadata()
        if metadata is None:  # the allocation dry run has no cache: no key, no output
            seen.zero_()
        else:
            self.op.attend(q, keys, turn, positions, metadata.slot_mapping[:ROWS] >= 0,
                           layer.window.kv_cache, metadata.block_table, layer.sink,
                           metadata.block_size, seen)
        low, out = self._new(ROWS, 2048), self._new(ROWS, HIDDEN)
        self._dense([low[:, :1024], low[:, 1024:]], [seen[:, :4096], seen[:, 4096:]], list(layer.wo_a))
        self._dense([out], [low], [layer.wo_b])
        return out

    def _experts(self, layer: Layer, x: Tensor) -> tuple[Tensor, Tensor]:
        """Rows 0..14 are routes, 15..19 the shared expert, in every buffer."""
        i32 = torch.int32
        both = self._new(ROUTES + ROWS, 2 * INNER)
        logits, probs = self._new(ROWS, 128, dtype=torch.float32), self._new(ROWS, 3, dtype=torch.float32)
        perm, groups, off = (self._new(n, dtype=i32) for n in (ROUTES, ROUTES, ROUTES + 1))
        gate, up = layer.shared_up
        tail = both[ROUTES:]
        self.op.open(x, layer.gate, layer.bias, [tail[:, :INNER], tail[:, INNER:]],
                     [gate[0], up[0]], [gate[1], up[1]], logits, probs, perm, groups, off, self.count)
        self.op.expert(False, x, *layer.up, perm, groups, off, both[:ROUTES])
        mid, out = self._new(ROUTES + ROWS, INNER), self._new(ROUTES + ROWS, HIDDEN)
        self.op.swiglu(both, probs.view(-1), mid)
        self.op.expert(True, mid[:ROUTES], *layer.down, perm, groups, off, out[:ROUTES])
        self._dense([out[ROUTES:]], [mid[ROUTES:]], [layer.shared_down])
        return out[:ROUTES], out[ROUTES:]

    def __call__(self, embeddings: Tensor, positions: Tensor) -> Tensor:
        """[5, 5120] embeddings to the collapsed FP32 hidden rows, before the last norm."""
        if embeddings.shape != (ROWS, HIDDEN) or positions.shape != (ROWS,):
            raise ValueError(f"V4.1 draft chain takes {ROWS} rows, got {tuple(embeddings.shape)}")
        residual = self._new(ROWS, 4, HIDDEN, dtype=torch.float32)
        layers = self.layers
        start = Balance(self.first, self.first, self.first[:, :, None].expand(-1, -1, 4).contiguous())
        x, _, mix = self._step(0, embeddings.half().contiguous(), None, residual, start,
                               layers[0].attn, layers[0].attn.norm)
        for i, layer in enumerate(layers):
            x, _, mix = self._step(1, self._attention(layer, x, positions), None, residual, mix,
                                   layer.ffn, layer.ffn.norm)
            routed, shared = self._experts(layer, x)
            after = layers[i + 1].attn if i + 1 < len(layers) else None
            x, hidden, mix = self._step(2, routed, shared, residual, mix, after,
                                        self.norm if after is None else after.norm)
        return hidden


def build(model: nn.Module) -> DraftChain:
    """Once per last-stage worker, after the weights are in place."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    if group.world_size != 4 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("V4.1 draft chain needs four SM70 cards in one tensor-parallel group")
    if group.device_communicator.ca_comm is None or group.device_communicator.ca_comm.disabled:
        raise ValueError("V4.1 draft chain needs direct access between the four cards")
    boxes = CustomAllreduce.create_shared_buffer(MAILBOX_BYTES, group=group.cpu_group)
    chain = DraftChain(model, group.rank_in_group, boxes)
    group.barrier()  # nobody may write into a mailbox before its owner has emptied it
    logger.info("V4.1 draft chain active: three draft layers on v41dk23, rank %d", chain.rank)
    return chain
