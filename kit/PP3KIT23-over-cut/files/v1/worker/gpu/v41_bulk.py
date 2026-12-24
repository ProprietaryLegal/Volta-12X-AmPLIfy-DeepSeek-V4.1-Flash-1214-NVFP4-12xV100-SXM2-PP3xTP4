# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_BULK: a prompt step's hand-off by the cards' copy engines.

NCCL sends with a kernel, and that kernel shares the card with the next prompt chunk: beside an 84 MB send the chunk's own kernels
run at 0.45 of their speed (profiled, 34 sends). It also begins to receive only when the receiving board's current step has
ended. Here no kernel runs on either side: the bytes land in a buffer on the receiving card beside its running chunk, and its step
then copies the landed tensors into their own memory, in the order of its stream. Two routes, chosen per rail from the PCI tree:

direct, where both cards hang under one PCIe switch. The sender's copy engine writes into the landing buffer. The number of the
hand-off follows the data into the same card, by the same way, so it cannot overtake them; the receiver's stream waits for it.

by the host, elsewhere: across the root ports of this host, copies written by one card into another have lost words. The sender's
copy engine writes the parts of the hand-off into pinned host memory, the receiver's takes each part as soon as it lies there. Two
words of host memory carry the order: `sent` counts the parts that have arrived there, `taken` the hand-offs that have left it.
Both ends cut a hand-off into the same parts, because the cut follows from the byte counts alone. Every card of a board shares the
board's way into host memory, 6.2 GB/s in all (measured 2026-12-23), against 6 GB/s for each rail inside the switch.

Cards wait for a word and write it as stream operations, not as kernels.
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.v1.worker.gpu.v41_hop import HostBlock, _card, one_switch, pair

SLOTS: Final = 2
PARTS: Final = 16
LEAST_PART: Final = 512 << 10
_ALIGN: Final = 256
_PAGE: Final = 4096
MOVING: Final = 256  # byte of the shared page where a sender that announces writes a hand-off's number as its bytes begin to move
_TO_CARD: Final = 1
_TO_HOST: Final = 2
_BETWEEN_CARDS: Final = 3
_AT_LEAST: Final = 0  # CU_STREAM_WAIT_VALUE_GEQ


@dataclass(frozen=True)
class Piece:
    """One copy: `count` bytes of field `field` from byte `start`, at byte `place` of the slot."""

    field: int
    start: int
    count: int
    place: int


def slot_bytes(sizes: Sequence[int]) -> int:
    return sum(-(-n // _ALIGN) * _ALIGN for n in sizes)


def cut(sizes: Sequence[int]) -> list[list[Piece]]:
    """The parts of a hand-off whose fields have these byte counts. A part is what one signal announces."""
    whole = slot_bytes(sizes)
    step = max(LEAST_PART, -(-whole // PARTS))
    parts: list[list[Piece]] = [[]]
    room, place = step, 0
    for field, size in enumerate(sizes):
        start = 0
        while start < size:
            if not room:
                parts.append([])
                room = step
            count = min(size - start, room)
            parts[-1].append(Piece(field, start, count, place + start))
            start += count
            room -= count
        place += -(-size // _ALIGN) * _ALIGN
    return parts


def _checked(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"PP_BULK {what} failed with CUDA {code}")


class _Lane:
    """A stream of its own for the copies of one end of a rail, and the two words it shares with the other end."""

    def __init__(self, block: HostBlock) -> None:
        self.block = block
        self.stream = torch.cuda.Stream()
        self.copy_call = CudaRTLibrary().lib.cudaMemcpyAsync
        self.copy_call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p]
        driver = ct.CDLL("libcuda.so.1")
        self.wait_call, self.write_call = driver.cuStreamWaitValue32_v2, driver.cuStreamWriteValue32_v2
        for call in (self.wait_call, self.write_call):
            call.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint]
        self.fill_call = driver.cuMemsetD32Async
        self.fill_call.argtypes = [ct.c_uint64, ct.c_uint32, ct.c_size_t, ct.c_void_p]
        self.sent, self.taken, self.moving = block.ptr, block.ptr + 128, block.ptr + MOVING
        self.parts = self.number = 0

    @property
    def slot(self) -> int:
        """Where this hand-off lies in host memory, as the host sees it."""
        size = (self.block.size - _PAGE) // SLOTS
        return self.block.view.data_ptr() + _PAGE + self.number % SLOTS * size

    def copy(self, to: int, source: int, count: int, kind: int) -> None:
        _checked(self.copy_call(to, source, count, kind, self.stream.cuda_stream), "copy")

    def wait(self, word: int, value: int) -> None:
        _checked(self.wait_call(self.stream.cuda_stream, word, value, _AT_LEAST), "wait")

    def write(self, word: int, value: int) -> None:
        # The driver puts a fence before this write: whoever sees it sees the copies launched before it.
        _checked(self.write_call(self.stream.cuda_stream, word, value, 0), "signal")

    def number_behind(self, data_end: int) -> None:
        """The hand-off's number into the partner's card, behind the data and by the same way."""
        _checked(self.fill_call(data_end, self.number, 1, self.stream.cuda_stream), "number")


@dataclass(frozen=True)
class Moved:
    """A hand-off on its way. `wait` lets the caller's stream go on only after it, and never stops the host."""

    event: torch.cuda.Event

    def is_completed(self) -> bool:
        return self.event.query()

    def wait(self) -> None:
        torch.cuda.current_stream().wait_event(self.event)


def _bytes(tensors: Sequence[torch.Tensor]) -> list[int]:
    for t in tensors:
        if not t.is_cuda or not t.is_contiguous():
            raise RuntimeError(f"PP_BULK: tensor {tuple(t.shape)} on {t.device} is not one piece of card memory")
    return [t.numel() * t.dtype.itemsize for t in tensors]


class BulkSend:
    """The sending card of one rail. Made at the same time as its partner's ``BulkTake``."""

    def __init__(self, pp: dist.ProcessGroup, partner: int, announces: bool = False) -> None:
        self.announces = announces
        mine = _card()
        self.direct = one_switch(mine, str(pair(pp, mine, partner)))
        source, handle, self.room = pair(pp, None, partner)  # type: ignore[misc]
        self.lane = _Lane(HostBlock.open(source))
        if self.direct:
            from vllm.distributed.device_communicators.custom_all_reduce import ops

            self.landing: int = ops.open_mem_handle(handle)

    def __call__(self, tensors: Sequence[torch.Tensor]) -> Moved:
        """The tensors must stay as they are until the returned hand-off has been waited for."""
        lane, sizes = self.lane, _bytes(tensors)
        if slot_bytes(sizes) > self.room:
            raise RuntimeError(f"PP_BULK: a hand-off of {sizes} bytes, the landing buffer holds {self.room}")
        lane.number += 1
        lane.stream.wait_stream(torch.cuda.current_stream())
        if self.announces:
            lane.write(lane.moving, lane.number)
        (self._to_card if self.direct else self._to_host)(tensors, sizes)
        return Moved(lane.stream.record_event())

    def _to_card(self, tensors: Sequence[torch.Tensor], sizes: Sequence[int]) -> None:
        lane, place = self.lane, self.landing
        if lane.number > 1:
            lane.wait(lane.taken, lane.number - 1)
        for t, size in zip(tensors, sizes, strict=True):
            lane.copy(place, t.data_ptr(), size, _BETWEEN_CARDS)
            place += -(-size // _ALIGN) * _ALIGN
        lane.number_behind(self.landing + self.room)

    def _to_host(self, tensors: Sequence[torch.Tensor], sizes: Sequence[int]) -> None:
        lane = self.lane
        if lane.number > SLOTS:
            lane.wait(lane.taken, lane.number - SLOTS)
        slot = lane.slot
        for part in cut(sizes):
            for p in part:
                lane.copy(slot + p.place, tensors[p.field].data_ptr() + p.start, p.count, _TO_HOST)
            lane.parts += 1
            lane.write(lane.sent, lane.parts)


class BulkTake:
    """The receiving card of one rail. Its landing buffer is taken from the card once, here."""

    def __init__(self, pp: dist.ProcessGroup, partner: int, most: Sequence[int]) -> None:
        mine = _card()
        self.direct = one_switch(mine, str(pair(pp, mine, partner)))
        self.room = room = slot_bytes(most)
        handle = None
        if self.direct:
            from vllm.distributed.device_communicators.custom_all_reduce import ops

            self.landing, handle = ops.allocate_shared_buffer_and_handle(room + _ALIGN)
            CudaRTLibrary().cudaMemset(ct.c_void_p(self.landing), 0, room + _ALIGN)
            torch.cuda.synchronize()
            block = HostBlock.make(_PAGE)
        else:
            self.buffer = torch.empty(room, dtype=torch.uint8, device=torch.device("cuda", torch.cuda.current_device()))
            self.landing = self.buffer.data_ptr()
            block = HostBlock.make(_PAGE + SLOTS * -(-room // _PAGE) * _PAGE)
        self.lane = _Lane(block)
        pair(pp, (block.source, handle, room), partner)
        self.free: torch.cuda.Event | None = None
        self.landed: tuple[torch.cuda.Event, list[int]] | None = None

    def __call__(self, out: Sequence[torch.Tensor]) -> None:
        """Fill `out` in the order of the caller's stream. The bytes travel beside what that stream still has to do."""
        self.land(_bytes(out))
        self.start(out)

    def land(self, sizes: list[int]) -> None:
        """The first half: the bytes come into the landing buffer. The caller's stream does not wait for them."""
        lane = self.lane
        if self.landed is not None:
            raise RuntimeError("PP_BULK: the landing buffer still holds a hand-off that has not been started")
        if slot_bytes(sizes) > self.room:
            raise RuntimeError(f"PP_BULK: a hand-off of {sizes} bytes, the landing buffer holds {self.room}")
        lane.number += 1
        if not self.direct:
            self._from_host(sizes)
        else:
            lane.wait(self.landing + self.room, lane.number)
        self.landed = lane.stream.record_event(), sizes

    def start(self, out: Sequence[torch.Tensor]) -> None:
        """The second half: `out` is filled in the order of the caller's stream, once the bytes lie in the landing buffer."""
        lane, sizes, landed = self.lane, _bytes(out), self.landed
        if landed is None or landed[1] != sizes:
            raise RuntimeError(f"PP_BULK: started for {sizes} bytes, landed {None if landed is None else landed[1]}")
        self.landed = None
        mine = torch.cuda.current_stream()
        mine.wait_event(landed[0])
        self.unload(out, sizes)
        self.free = mine.record_event()
        if self.direct:
            lane.stream.wait_event(self.free)
            lane.write(lane.taken, lane.number)

    def _from_host(self, sizes: Sequence[int]) -> None:
        lane = self.lane
        if self.free is not None:
            lane.stream.wait_event(self.free)
        slot = lane.slot
        for part in cut(sizes):
            lane.parts += 1
            lane.wait(lane.sent, lane.parts)
            for p in part:
                lane.copy(self.landing + p.place, slot + p.place, p.count, _TO_CARD)
        lane.write(lane.taken, lane.number)

    def unload(self, out: Sequence[torch.Tensor], sizes: Sequence[int]) -> None:
        mine, place = torch.cuda.current_stream().cuda_stream, self.landing
        for t, size in zip(out, sizes, strict=True):
            _checked(self.lane.copy_call(t.data_ptr(), place, size, _BETWEEN_CARDS, mine), "unload")
            place += -(-size // _ALIGN) * _ALIGN
