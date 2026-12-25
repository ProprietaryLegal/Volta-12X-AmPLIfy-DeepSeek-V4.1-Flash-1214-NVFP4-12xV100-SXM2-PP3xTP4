# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_BULK without cards: the two real ends of a rail, on streams that are threads.

A stream here does its work one after the other, late and at its own pace, while the host has long gone on, as a card does. The
sender writes each hand-off into the same memory again as soon as the last one has been waited for; the receiver keeps every
result. So a missing wait shows as wrong words. The copies themselves and the driver's stream operations are tested on the cards.
"""

import ctypes as ct
import queue
import random
import sys
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu import v41_bulk as bulk

pytestmark = pytest.mark.cpu_test


class Stream:
    made: "list[Stream]" = []
    naming = threading.Lock()
    pace = threading.local()

    def __init__(self) -> None:
        with Stream.naming:
            self.cuda_stream, self.pause = len(Stream.made), Stream.pace.seconds
            Stream.made.append(self)
        self.jobs: queue.Queue[Callable[[], object]] = queue.Queue()
        self.luck = random.Random(self.cuda_stream)
        threading.Thread(target=self.work, daemon=True).start()

    def work(self) -> None:
        while True:
            job = self.jobs.get()
            time.sleep(self.luck.random() * self.pause)
            job()

    def record_event(self) -> threading.Event:
        event = threading.Event()
        self.jobs.put(event.set)
        return event

    def wait_event(self, event: threading.Event) -> None:
        self.jobs.put(event.wait)

    def wait_stream(self, other: "Stream") -> None:
        self.wait_event(other.record_event())


class Block:
    """Host memory both ends see."""

    def __init__(self, size: int) -> None:
        self.size, self.view = size, torch.zeros(size // 4, dtype=torch.int32)
        self.ptr, self.source = self.view.data_ptr(), self


@pytest.fixture(params=[True, False], ids=["direct", "host"])
def cards(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> SimpleNamespace:
    Stream.made = []
    here = threading.local()
    monkeypatch.setattr(bulk, "DIRECT", request.param, raising=False)
    mail: dict[int, queue.Queue[object]] = {0: queue.Queue(), 1: queue.Queue()}

    def copy(to: int, source: int, count: int, _kind: int, stream: int) -> int:
        Stream.made[stream].jobs.put(lambda: ct.memmove(to, source, count))
        return 0

    def wait(stream: int, word: int, value: int, how: int) -> int:
        assert how == 0  # at least

        def job() -> None:
            while ct.c_uint32.from_address(word).value < value:
                time.sleep(0.0001)

        Stream.made[stream].jobs.put(job)
        return 0

    def write(stream: int, word: int, value: int, _flags: int) -> int:
        cell = ct.c_uint32.from_address(word)
        Stream.made[stream].jobs.put(lambda: setattr(cell, "value", value))
        return 0

    def fill(word: int, value: int, count: int, stream: int) -> int:
        assert count == 1
        return write(stream, word, value, 0)

    def pair(_pp: object, mine: object, partner: int) -> object:
        mail[partner].put(mine)
        return mail[1 - partner].get(timeout=10)

    def allocate(size: int) -> tuple[int, int]:
        kept.append(torch.zeros(size, dtype=torch.uint8))
        return kept[-1].data_ptr(), kept[-1].data_ptr()

    kept: list[torch.Tensor] = []
    ops = SimpleNamespace(allocate_shared_buffer_and_handle=allocate, open_mem_handle=lambda handle: handle)
    monkeypatch.setitem(sys.modules, "vllm.distributed.device_communicators.custom_all_reduce", SimpleNamespace(ops=ops))
    monkeypatch.setattr(bulk, "_card", lambda: "")
    monkeypatch.setattr(bulk, "one_switch", lambda _a, _b: request.param)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    empty = torch.empty
    driver = SimpleNamespace(cuStreamWaitValue32_v2=wait, cuStreamWriteValue32_v2=write, cuMemsetD32Async=fill)
    monkeypatch.setattr(bulk, "HostBlock", SimpleNamespace(make=Block, open=lambda source: source))
    monkeypatch.setattr(bulk, "pair", pair)
    monkeypatch.setattr(bulk, "CudaRTLibrary", lambda: SimpleNamespace(lib=SimpleNamespace(cudaMemcpyAsync=copy), cudaMemset=lambda *_: None))
    monkeypatch.setattr(bulk.ct, "CDLL", lambda _name: driver)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: here.main)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "empty", lambda *a, device=None, **k: empty(*a, **k))
    monkeypatch.setattr(bulk, "_bytes", lambda ts: [t.numel() * t.dtype.itemsize for t in ts])
    return here


def content(i: int, rows: int, mirror: bool) -> list[torch.Tensor]:
    words = [rows * 64, rows] + [rows * 8, rows * 2] * mirror
    return [torch.arange(n, dtype=torch.int32) * 65537 + i * 1000 + k for k, n in enumerate(words)]


STEPS = [(4092, False), (4092, True), (9, True), (877, False), (4092, False), (4092, True), (1024, True), (4092, False)] * 3


def rail(cards: SimpleNamespace, slow_taker: float, slow_sender: float = 0.0005) -> int:
    """All steps through one rail; the number of hand-offs that arrived with a wrong word."""
    most = [t.numel() * 4 for t in content(0, 4096, True)]
    wrong: list[int] = []

    def taker() -> None:
        Stream.pace.seconds = slow_taker
        cards.main = main = Stream()
        take = bulk.BulkTake(None, 1, most)
        for i, (rows, mirror) in enumerate(STEPS):
            want = content(i, rows, mirror)
            out = [torch.full_like(t, -1) for t in want]
            take(out)
            main.jobs.put(lambda i=i, out=out, want=want: wrong.extend(i for a, b in zip(out, want) if not torch.equal(a, b)))
        assert main.record_event().wait(30)

    def sender() -> None:
        Stream.pace.seconds = slow_sender
        cards.main = main = Stream()
        send = bulk.BulkSend(None, 0)
        memory = [torch.zeros(t.numel(), dtype=torch.int32) for t in content(0, 4096, True)]
        moved = None
        for i, (rows, mirror) in enumerate(STEPS):
            if moved is not None:
                moved.wait()
            made = content(i, rows, mirror)
            mine = [m[: t.numel()] for m, t in zip(memory, made)]
            main.jobs.put(lambda mine=mine, made=made: [m.copy_(t) for m, t in zip(mine, made)])  # the forward
            moved = send(mine)
        moved.wait()  # as the engine does before it lets the memory go
        assert main.record_event().wait(30)

    failed: list[BaseException] = []

    def guarded(run: Callable[[], None]) -> None:
        try:
            run()
        except BaseException as e:
            failed.append(e)

    ends = [threading.Thread(target=guarded, args=(end,)) for end in (taker, sender)]
    [e.start() for e in ends]
    [e.join(60) for e in ends]
    assert not failed, failed
    return len(set(wrong))


@pytest.mark.parametrize("slow", [(0.0005, 0.0005), (0.02, 0.0005), (0.0005, 0.02)])
def test_every_word_arrives(cards: SimpleNamespace, slow: tuple[float, float]) -> None:
    assert rail(cards, *slow) == 0


@pytest.mark.parametrize("missing", ["room", "arrival", "forward", "landing", "order"])
def test_a_missing_wait_shows(cards: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    lane, send = bulk._Lane, bulk.BulkSend
    wait, to_card, behind = lane.wait, send._to_card, lane.number_behind
    if missing == "room":  # the sender does not look whether the place is free
        monkeypatch.setattr(lane, "wait", lambda self, word, value: word == self.taken or wait(self, word, value))
    elif missing == "arrival":  # the receiver does not wait for the bytes
        monkeypatch.setattr(lane, "wait", lambda self, word, value: word != self.taken or wait(self, word, value))
    elif missing == "forward":  # the sender copies before its forward has written
        monkeypatch.setattr(Stream, "wait_stream", lambda self, other: None)
    elif missing == "landing":  # the landing buffer is given back before the step has taken its tensors
        monkeypatch.setattr(bulk.BulkTake, "free", property(lambda self: None, lambda self, value: None), raising=False)
        monkeypatch.setattr(Stream, "wait_event", lambda self, event: event is None or self.jobs.put(event.wait))
    else:  # the number travels before the data
        if not bulk.DIRECT:
            pytest.skip("only the direct route has a number behind the data")

        def early(self, tensors, sizes) -> None:
            behind(self.lane, self.landing + self.room)
            to_card(self, tensors, sizes)

        monkeypatch.setattr(send, "_to_card", early)
    slow = (0.0005, 0.02) if missing in ("arrival", "forward", "order") else (0.02, 0.0005)
    assert rail(cards, *slow) > 0


@pytest.mark.parametrize("sizes", [[83804160, 16368], [83804160, 16368, 1047552, 261888], [16368, 1047552, 261888], [36864, 36], [1]])
def test_the_cut(sizes: list[int]) -> None:
    parts = bulk.cut(sizes)
    assert 1 <= len(parts) <= bulk.PARTS and all(parts)
    seen = [torch.zeros(n, dtype=torch.uint8) for n in sizes]
    slot = torch.zeros(bulk.slot_bytes(sizes), dtype=torch.uint8)
    for p in (p for part in parts for p in part):
        seen[p.field][p.start : p.start + p.count] += 1
        slot[p.place : p.place + p.count] += 1
    assert all(bool((s == 1).all()) for s in seen) and int(slot.max()) == 1
