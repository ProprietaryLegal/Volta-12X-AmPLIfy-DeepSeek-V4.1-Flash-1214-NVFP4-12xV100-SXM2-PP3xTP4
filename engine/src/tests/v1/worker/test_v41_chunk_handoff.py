# SPDX-License-Identifier: Apache-2.0
"""Prompt chunks beside rounds, two real ends of one boundary without cards: streams are threads (test_v41_bulk.py).

The sending board writes each chunk into the same memory again as soon as its hand-off lets it, and the
receiving board starts it zero to three steps after the bytes may begin to land. Expected words are arithmetic."""

import queue
import random
import threading
from types import SimpleNamespace

import pytest
import torch

from tests.v1.worker.test_v41_bulk import Stream, cards  # noqa: F401
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import v41_bulk as bulk
from vllm.v1.worker.gpu import v41_chunk_handoff as chunk
from vllm.v1.worker.gpu.v41_pp_handoff import LeanHandoff, SkippedPrompt, TensorField

pytestmark = pytest.mark.cpu_test
WIDTH = 16
FIELDS = (
    TensorField("hidden", (4, WIDTH), torch.float32), TensorField("pre", (4,), torch.float32),
    TensorField("kv_rows", (8,), torch.float16), TensorField("index_keys", (4,), torch.float16),
)
KEPT: list[object] = []
CHUNKS = [(4092, False), (877, False), (4092, True), (9, False), (4092, False), (1665, True)] * 4


def plan(i: int, rows: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_scheduled_tokens={f"r{i}": rows}, total_num_scheduled_tokens=rows, v41_slots={f"r{i}": i % 8}, scheduled_spec_decode_tokens={},
    )


def words(i: int, rows: int) -> dict[str, torch.Tensor]:
    return {
        f.name: ((torch.arange(rows * torch.Size(f.tail).numel()) * 7 + i * 131 + k) % 2039).to(f.dtype).view(rows, *f.tail)
        for k, f in enumerate(FIELDS)
    }


def rounds(rank: int) -> SimpleNamespace:
    me = SimpleNamespace(
        chunks_apart=True, pp=SimpleNamespace(rank_in_group=rank, ranks=[0, 1], cpu_group=None),
        tp=SimpleNamespace(world_size=1, rank_in_group=0, all_gather=lambda t, dim: t), device=torch.device("cpu"),
        send_schema=FIELDS if rank == 0 else (), receive_schema=FIELDS if rank == 1 else (), send_mirror=True, receive_mirror=True,
    )
    me.quarters = lambda step, tensors: LeanHandoff.quarters(me, step, tensors)
    return me


def boundary(cards: SimpleNamespace, own_copy: bool, slow_sender: float, slow_taker: float) -> int:  # noqa: F811
    """-> chunks that arrived with a wrong word"""
    engine: queue.Queue[int] = queue.Queue()
    begun = threading.Semaphore(1)  # the engine's rule: no chunk ends here while the one before it waits, not begun, on the next board
    wrong, failed = set(), []
    kept: list[object] = KEPT  # a card frees memory in the order of its stream; here threads may still write

    def sender() -> None:
        Stream.pace.seconds = slow_sender
        cards.main = main = Stream()
        lane, memory = chunk.ChunkHandoff(rounds(0), "long", 4096, own_copy), torch.zeros(4096 * 400, dtype=torch.uint8)
        kept.extend((lane, memory))
        for i, (rows, skipped) in enumerate(CHUNKS):
            made, place, out = words(i, rows), 0, {}
            for name, t in made.items():
                n = t.numel() * t.dtype.itemsize
                out[name] = memory[place : place + n].view(t.dtype).view(t.shape)
                place += -(-n // 256) * 256
            main.jobs.put(lambda out=out, made=made: [out[k].copy_(made[k]) for k in made])  # the last part's kernels
            assert begun.acquire(timeout=60)
            lane.send(plan(i, rows), (SkippedPrompt if skipped else IntermediateTensors)(out))
            engine.put(i)
        lane.moved.wait()
        assert main.record_event().wait(60)

    def taker() -> None:
        Stream.pace.seconds = slow_taker
        cards.main = main = Stream()
        lane, luck = chunk.ChunkHandoff(rounds(1), "long", 4096, own_copy), random.Random(5)
        kept.append(lane)
        for i, (rows, skipped) in enumerate(CHUNKS):
            if luck.random() < 0.5:
                engine.get(timeout=60)  # the header is there at once, or it comes later
                lane.expect(plan(i, rows))
            else:
                lane.expect(plan(i, rows))
                engine.get(timeout=60)
            for _ in range(luck.randint(0, 3)):
                lane.poll()
            got, want = lane.take(plan(i, rows)), words(i, rows)
            kept.append(got)
            begun.release()
            assert got.sender_stopped is skipped
            names = [f.name for f in FIELDS][skipped:]
            main.jobs.put(lambda i=i, got=got, want=want, names=names: wrong.update([i] if any(not torch.equal(got[k], want[k]) for k in names) else []))
        assert main.record_event().wait(60)

    def guarded(run) -> None:
        try:
            run()
        except BaseException as e:
            failed.append(e)

    ends = [threading.Thread(target=guarded, args=(end,)) for end in (taker, sender)]
    [e.start() for e in ends]
    [e.join(90) for e in ends]
    assert not failed, failed
    return len(wrong)


@pytest.mark.parametrize("own_copy", [True, False])
@pytest.mark.parametrize("slow", [(0.0005, 0.0005), (0.01, 0.0005), (0.0005, 0.01)])
def test_every_word_arrives(cards, own_copy, slow):  # noqa: F811
    assert boundary(cards, own_copy, *slow) == 0


@pytest.mark.parametrize("fault", ["copy too early", "memory given back", "begun before it lies there"])
def test_a_missing_wait_shows(cards, monkeypatch, fault):  # noqa: F811
    if fault == "copy too early":  # the lane's own copy is written again while the last one still leaves
        monkeypatch.setattr(bulk.Moved, "wait", lambda self: None)
        assert boundary(cards, True, 0.01, 0.0005) > 0
    elif fault == "memory given back":  # no copy of its own and nobody waits
        monkeypatch.setattr(bulk.Moved, "wait", lambda self: None)
        assert boundary(cards, False, 0.01, 0.0005) > 0
    else:
        start = bulk.BulkTake.start

        def early(self, out):
            done = threading.Event()
            done.set()
            self.landed = done, self.landed[1]
            start(self, out)

        monkeypatch.setattr(bulk.BulkTake, "start", early)
        assert boundary(cards, True, 0.01, 0.0005) > 0


def one_end(cards) -> tuple[chunk.ChunkHandoff, list]:  # noqa: F811
    """The receiving end alone, its partner a stand-in that only writes headers."""
    lane = object.__new__(chunk.ChunkHandoff)
    lane.rounds, lane.lane, lane.max_rows, lane.taken, lane.tp, lane.incoming = rounds(1), "long", 4096, 0, rounds(1).tp, chunk.Nothing()
    landed: list = []
    lane.bulk_take = SimpleNamespace(land=landed.append)
    lane.headers_in = chunk._Headers(SimpleNamespace(view=torch.zeros(1024, dtype=torch.int32)))
    return lane, landed


def test_order_is_refused_when_it_is_not_the_senders(cards):  # noqa: F811
    lane, landed = one_end(cards)
    with pytest.raises(RuntimeError, match="not expected"):
        lane.take(plan(0, 877))
    lane.expect(plan(0, 877))
    assert not landed
    lane.poll()
    assert not landed and isinstance(lane.incoming, chunk.Expected)
    with pytest.raises(RuntimeError, match="has not begun"):
        lane.expect(plan(1, 877))
    lane.headers_in.block.view[bulk.MOVING // 4] = 1
    lane.headers_in.write(lane._step(1, plan(1, 877)).control())  # another chat's chunk of the same size
    with pytest.raises(RuntimeError, match="schedule mismatch"):
        lane.poll()
    lane.headers_in.block.view[bulk.MOVING // 4] = 0
    lane.headers_in.write(lane._step(1, plan(0, 877)).control())
    lane.poll()
    assert not landed  # launched, but the board before still computes: nothing may wait on a stream for it
    lane.headers_in.block.view[bulk.MOVING // 4] = 1
    lane.poll()
    assert landed == [[877 * 64 * 4, 877 * 16, 877 * 16, 877 * 8]] and isinstance(lane.incoming, chunk.Landing)
    with pytest.raises(RuntimeError, match="another one begins"):
        lane.take(plan(0, 878))
    with pytest.raises(RuntimeError, match="needs more than 8"):
        one_end(cards)[0].expect(plan(0, 8))


def test_a_header_nobody_has_read_is_not_written_over(cards):  # noqa: F811
    lane, _ = one_end(cards)
    for i in range(1, chunk.HEADERS + 1):
        lane.headers_in.write(lane._step(i, plan(i, 877)).control())
    with pytest.raises(RuntimeError, match="has only read the header of 0"):
        lane.headers_in.write(lane._step(chunk.HEADERS + 1, plan(9, 877)).control())
    lane.headers_in.block.view[bulk.MOVING // 4] = 1
    lane.expect(plan(1, 877))
    lane.headers_in.write(lane._step(chunk.HEADERS + 1, plan(9, 877)).control())


def test_closing_does_not_wait_for_a_board_that_is_gone(cards, monkeypatch):  # noqa: F811
    monkeypatch.setattr(chunk, "WAIT_SECONDS", 0.05)
    lane, _ = one_end(cards)
    lane.sent, lane.moved = 3, SimpleNamespace(is_completed=lambda: False)
    with pytest.raises(RuntimeError, match="chunk 3 has not left"):
        lane.close()


def test_rounds_refuse_a_chunk_and_chunks_need_their_own_way():
    with pytest.raises(ValueError, match="own hand-off"):
        chunk.ChunkHandoff(SimpleNamespace(chunks_apart=False), "long", 4096, True)
