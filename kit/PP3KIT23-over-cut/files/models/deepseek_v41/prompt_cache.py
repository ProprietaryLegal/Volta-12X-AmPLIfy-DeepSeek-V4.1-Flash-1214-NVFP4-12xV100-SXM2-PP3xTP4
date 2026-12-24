# SPDX-License-Identifier: Apache-2.0
"""Kit 23 experiment. One immutable target per worker, eager reads only.

A single driver allocation borrows only bytes already unmapped from KV.
Any physical KV growth first revokes the whole loan. No graph refers to
these addresses. Rebuild lazily from resident segment banks on the next
full read. The quantized decode banks are never modified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import TYPE_CHECKING

import torch

from vllm import envs

if TYPE_CHECKING:
    from .kv_store import V41PackedKV


class Mode(Enum):
    OFF = "0"
    RESTORE = "1"
    PAIRS = "2"
    ALL = "3"


_MIB = 1 << 20
MODE = Mode(envs.VLLM_V41_PROMPT_CACHE)
ENABLED = MODE is not Mode.OFF
_PAIR_SHAPES = frozenset(((1280, 8192, 1), (2048, 5120, 1)))


class Half(Enum):
    """The FP16 matrices of mode ALL, borrowed kind by kind."""

    PAIRS = "wq_b and wo_b"
    JOINED = "the shared expert's gate and up, one matrix"
    ENGRAM = "the Engram projections"


@dataclass(frozen=True)
class _Exact:
    """Where one torch.mm gives the bytes of today's packed multiply."""

    kind: Half
    rows: tuple[tuple[int, int], ...]
    # The packed bytes do not depend on the row count, so a chunk may be padded
    # with zero rows up to the next exact count while that is still faster.
    stretch: float

    def count(self, rows: int) -> int | None:
        """The exact row count to run ``rows`` at, or None: run packed."""
        for first, last in self.rows:
            if rows <= last:
                n = max(first, rows)
                return n if rows > 64 and n <= rows * self.stretch else None
        return None

    def multiply(
        self, rows: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
    ) -> None:
        have = rows.shape[0]
        n = self.count(have)
        if n is None:
            raise RuntimeError(f"No exact FP16 multiply at {have} rows")
        if n == have:
            torch.mm(rows, weight, out=out)
            return
        padded = rows.new_zeros((n, rows.shape[1]))
        padded[:have].copy_(rows)
        out.copy_(torch.mm(padded, weight)[:have])


# MEASURED 2026-12-23 on V100s at every row count from 65 to 4,096 with real
# 1214 weights: the same ranges in two layers and in every rank's share tried
# (cuBLAS picks its order of sums from the shape alone). gate and up are equal
# only as one 1,152-column matrix; apart they differ at every count.
_JOINED = _Exact(Half.JOINED, ((1665, 2176), (3713, 4096)), 2.0)
_EXACT = {
    (1280, 8192, 1): _Exact(Half.PAIRS, ((65, 896), (937, 2560), (2985, 4096)), 1.25),
    (2048, 5120, 1): _Exact(
        Half.PAIRS,
        ((65, 512), (641, 896), (937, 1024), (1217, 2560), (2985, 4096)),
        1.25,
    ),
    (6144, 6400, 1): _Exact(
        Half.ENGRAM,
        (
            (257, 384),
            (641, 768),
            (1025, 1152),
            (1409, 1536),
            (1793, 2048),
            (2177, 2432),
            (2561, 2816),
            (3073, 3200),
            (3457, 3584),
            (3841, 4096),
        ),
        1.25,
    ),
}
# ms of a full chunk each layer (or Engram) saves, to pick what fits.
_SAVES = {Half.PAIRS: 1.1, Half.JOINED: 1.7, Half.ENGRAM: 2.8}
_KIND_MIB = {Half.PAIRS: 40.0, Half.JOINED: 11.25, Half.ENGRAM: 75.0}
_SHARED_K, _SHARED_N = 5120, 576


def choose(
    layers: int, engrams: int, unused: int
) -> tuple[frozenset[Half], int]:
    """The kinds worth most time for a stage of ``layers`` layers that applies
    ``engrams`` Engrams, whose matrices fit ``unused`` bytes, and the bytes to
    borrow (whole 2 MiB pages)."""
    count = {Half.PAIRS: layers, Half.JOINED: layers}
    if engrams:
        count[Half.ENGRAM] = engrams
    best: tuple[float, frozenset[Half], int] = (0.0, frozenset(), 0)
    for n in range(1, len(count) + 1):
        for kinds in combinations(count, n):
            mib = sum(count[k] * _KIND_MIB[k] for k in kinds)
            size = math.ceil(mib / 2) * 2 * _MIB
            saved = sum(count[k] * _SAVES[k] for k in kinds)
            if size <= unused and saved > best[0]:
                best = (saved, frozenset(kinds), size)
    return best[1], best[2]


# TP4: Q8 wq_a and wkv, Q5 wq_b, wo_b, gate/up and Engram.
_PACKED = frozenset(
    (
        (5120, 1280, 4),
        (5120, 512, 4),
        (1280, 8192, 1),
        (2048, 5120, 1),
        (5120, 576, 1),
        (6144, 6400, 1),
    )
)
# Per block 45.0625 MiB, plus two 28.125 MiB Engram projections on X.
_MIB_BY_SOURCES = {(2, 8): 688, (14, 20): 632, (20,): 542}


@dataclass(frozen=True)
class _Entry:
    # Keep all source addresses live until release, including the high plane.
    source: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    stream: int
    value: tuple[torch.Tensor, ...]
    filled: torch.cuda.Event | None = None


class _Loan:
    def __init__(
        self, store: V41PackedKV, size: int, kinds: frozenset[Half] = frozenset()
    ) -> None:
        from vllm.model_executor.layers.quantization.gguf_shared_prefill import (
            _DeviceView,
        )

        from .kv_pages import _Mapping

        self.owner = store
        self.kinds = kinds
        self.mapping = _Mapping(store.device, size, size)
        self.mapping.grow(size)
        view = _DeviceView(self.mapping.base, (size,), "|u1")
        self.arena = torch.as_tensor(view, device=store.device)
        if self.arena.data_ptr() != self.mapping.base:
            raise RuntimeError("Dense loan must be a zero-copy view")
        self.offset = 0
        self.entries: dict[int, _Entry] = {}
        self.hits = 0

    def take(self, like: torch.Tensor) -> torch.Tensor:
        return (
            self.reserve(like.numel() * like.element_size())
            .view(like.dtype)
            .view(like.shape)
        )

    def reserve(self, size: int) -> torch.Tensor:
        start = self.offset
        self.offset += size
        if self.offset > self.arena.numel() or start % 256:
            raise RuntimeError("Dense cache admission and restored layout disagree")
        return self.arena[start : self.offset]

    def get(
        self,
        codes: torch.Tensor,
        high: torch.Tensor,
        scales: torch.Tensor,
        fmt: int,
        k: int,
        n: int,
        weight: torch.Tensor,
        stats: torch.Tensor,
        half: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        key = codes.data_ptr()
        stream = int(torch.cuda.current_stream(codes.device).cuda_stream)
        entry = self.entries.get(key)
        if entry is not None:
            if (
                entry.stream != stream
                or high.data_ptr() != entry.source[1].data_ptr()
                or scales.data_ptr() != entry.source[2].data_ptr()
            ):
                raise RuntimeError("Dense projection stream or source changed")
            self.hits += 1
            return entry.value
        if not half:
            weight, stats = self.take(weight), self.take(stats)
        torch.ops._C.gguf_dense_restore_canonical_sm70_out(
            weight, stats, codes, high, scales, fmt, k, n
        )
        value: tuple[torch.Tensor, ...]
        if not half:
            value = (weight, stats)
        else:
            restored = self.reserve(k * n * 2).view(torch.float16).view(k, n)
            torch.ops._C.gguf_affine_dequantize_sm70_out(restored, weight, stats, 5, 32)
            value = (restored,)
        self.entries[key] = _Entry((codes, high, scales), stream, value)
        return value

    def joined(self, gate: torch.nn.Module, up: torch.nn.Module) -> torch.Tensor:
        """[5120, 1152] FP16: the gate's columns, then the up projection's."""
        from vllm.model_executor.layers.quantization.gguf_dense_hmma import workspace

        parts = []
        for module in (gate, up):
            (p,) = module.gguf_tm_projections
            shape = tuple(p.kernel.config.partition_weight_shape)
            if shape != (_SHARED_K, _SHARED_N) or p.segment_format != 1:
                raise RuntimeError(f"V4.1 shared expert {shape} is not Q5 5120 x 576")
            parts.append((p.codes, p.segment_high, p.stats))
        key = parts[0][0].data_ptr()
        stream = torch.cuda.current_stream(parts[0][0].device)
        entry = self.entries.get(key)
        if entry is not None:
            if entry.stream != int(stream.cuda_stream):
                assert entry.filled is not None
                entry.filled.wait(stream)
            self.hits += 1
            return entry.value[0]
        k, n = _SHARED_K, _SHARED_N
        joined = self.reserve(k * 2 * n * 2).view(torch.float16).view(k, 2 * n)
        scratch = workspace(joined.device, False)
        weight = scratch["weight"][: k * n // 2].view(torch.int32).view(k, -1)
        stats = scratch["stats"][: k // 32 * n * 8].view(torch.int64).view(k // 32, n)
        half = torch.empty((k, n), dtype=torch.float16, device=joined.device)
        for i, (codes, high, scales) in enumerate(parts):
            torch.ops._C.gguf_dense_restore_canonical_sm70_out(
                weight, stats, codes, high, scales, 1, k, n
            )
            torch.ops._C.gguf_affine_dequantize_sm70_out(half, weight, stats, 5, 32)
            joined[:, i * n : (i + 1) * n].copy_(half)
        self.entries[key] = _Entry(
            parts[0], int(stream.cuda_stream), (joined,), stream.record_event()
        )
        return joined


_loan: _Loan | None = None


def resident() -> int:
    return 0 if _loan is None else _loan.mapping.mapped


def hits() -> int:
    return 0 if _loan is None else _loan.hits


def wants(tokens: int) -> bool:
    """Whether a prompt chunk of this length uses a borrowed matrix."""
    return tokens > 64 if MODE is Mode.ALL else tokens in (4092, 4096)


def _unused(store: V41PackedKV) -> int:
    return sum(
        t.mapping.size - t.mapping.mapped
        for slot in store.loan_slots
        for t in slot.tables
    )


def fits(growth: int) -> bool:
    """Whether the loan can stay while the KV maps ``growth`` more bytes: KV
    and loan together never exceed the KV's own full size."""
    return (
        _loan is not None
        and MODE is Mode.ALL
        and _unused(_loan.owner) - growth >= _loan.mapping.mapped
    )


def borrow(store: V41PackedKV, layers: int, engrams: int) -> None:
    global _loan
    if not ENABLED or not store.paged or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prompt weight loans require eager execution and paged KV")
    if _loan is not None:
        if _loan.owner is not store:
            raise RuntimeError("Multiple dense loan owners in a worker")
        return
    if store._warm_slots:
        # Profile and capture run before initial admission at full KV capacity.
        return
    if MODE is Mode.ALL:
        kinds, size = choose(layers, engrams, _unused(store))
        if kinds:
            _loan = _Loan(store, size, kinds)
        return
    if len(store.loan_slots) != 8 or store.max_len != 524288:
        raise ValueError("Prompt weight loans require the F8allon layout")
    size = _MIB_BY_SOURCES[tuple(sorted(store.sources))] * _MIB
    if MODE is Mode.PAIRS:
        # Two 10,485,760-element half matrices per layer.
        size = layers * 40 * _MIB
    if _unused(store) >= size:
        _loan = _Loan(store, size)


def release() -> None:
    global _loan
    if _loan is not None:
        # close synchronizes the entire device before unmapping, including
        # the shared expert stream. No torch caching allocator to drain.
        _loan.mapping.close()
        _loan = None


def packed(
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    fmt: int,
    k: int,
    n: int,
    weight: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        _loan is None
        or MODE is not Mode.RESTORE
        or (k, n, fmt) not in _PACKED
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    w, s = _loan.get(codes, high, scales, fmt, k, n, weight, stats)
    return w, s


def wo_a(
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    stats: torch.Tensor,
) -> torch.Tensor | None:
    if _loan is None or MODE is not Mode.RESTORE:
        return None
    (result,) = _loan.get(codes, high, scales, 1, 4096, 2048, weight, stats, half=True)
    return result


def pair(
    rows: torch.Tensor,
    output: torch.Tensor,
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    fmt: int,
    k: int,
    n: int,
    weight: torch.Tensor,
    stats: torch.Tensor,
) -> bool:
    """Write rows x matrix to ``output`` from the borrowed FP16 matrix; False
    where the packed multiply runs."""
    if _loan is None:
        return False
    exact = _EXACT.get((k, n, fmt))
    if exact is None or torch.cuda.is_current_stream_capturing():
        return False
    if MODE is Mode.ALL:
        use = exact.kind in _loan.kinds and exact.count(rows.shape[0]) is not None
    else:
        use = (
            MODE is Mode.PAIRS
            and rows.shape[0] in (4092, 4096)
            and (k, n, fmt) in _PAIR_SHAPES
        )
    if not use:
        return False
    (half,) = _loan.get(codes, high, scales, fmt, k, n, weight, stats, half=True)
    exact.multiply(rows, half, output)
    return True


def shared_pair(
    rows: torch.Tensor, gate: torch.nn.Module, up: torch.nn.Module
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The shared expert's gate and up outputs from one FP16 multiply, or None
    where the packed multiplies run."""
    if (
        _loan is None
        or Half.JOINED not in _loan.kinds
        or _JOINED.count(rows.shape[0]) is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if rows.dtype != torch.float16 or rows.shape[1] != _SHARED_K:
        raise ValueError("V4.1 shared expert needs FP16 rows of 5,120")
    both = rows.new_empty((rows.shape[0], 2 * _SHARED_N))
    _JOINED.multiply(rows, _loan.joined(gate, up), both)
    return both[:, :_SHARED_N].contiguous(), both[:, _SHARED_N:].contiguous()
