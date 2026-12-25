# SPDX-License-Identifier: Apache-2.0
"""The V4.1 store's worker while saves wait for the disk: real saves, the real writer thread, real files.

Seen on a server: about 3,200 saves waited on every worker and every step walked all of them. The writer thread is held
here by a job of its own in front of the saves (a disk that does not answer)."""

import itertools
import threading
from concurrent.futures import Future
from pathlib import Path

import pytest
import torch

from vllm.models.deepseek_v41.store_io import SlotState, WorkerStore
from vllm.v1.core.sched.v41_store import (
    C_ROW,
    I_ROW,
    RING_ROWS,
    RING_WIDTH,
    Chunk,
    ChunkId,
    DropOp,
    EntryId,
    Geometry,
    PerCard,
    Pool,
    SaveOp,
    Stage,
    Tier,
)
from vllm.v1.core.sched.v41_store_files import FailureRecords, StoreDirs, chunk_written

pytestmark = pytest.mark.cpu_test
END = 160  # one prompt's rows: a head of one save
GEOMETRY = Geometry(stages=(Stage(0, 2, ((1, 2),), (1,), (), ()),), tp=1, block_size=16, grain=16, window=134, per_card=PerCard.PER_RANK)


class Bed:
    def __init__(self, root: Path) -> None:
        (root / "failures").mkdir()
        self.dirs, self.failures = StoreDirs(root / "set"), FailureRecords(root / "failures")
        self.store = WorkerStore(GEOMETRY, 0, 0, self.dirs, barrier=lambda: None)
        self.store.boot(self.failures)
        self.gates: list[threading.Event] = []
        self.state = SlotState(
            host={1: torch.ones(END, C_ROW, dtype=torch.uint8)}, hot={}, index={1: torch.ones(END, I_ROW, dtype=torch.uint8)},
            rings=[], ring_layers=[1], kv_caches={}, block_ids={},
        )

    def hold_the_disk(self) -> threading.Event:
        gate = threading.Event()
        self.gates.append(gate)
        self.store._writer_thread.submit(gate.wait)
        return gate

    def save(self, name: str) -> ChunkId:
        head = Chunk(ChunkId(name), 0, END, Tier.RAM, Pool.CONVERSATION)
        op = SaveOp(EntryId(f"entry-{name}"), 0, END, 0, 0, (), (), head)
        self.store.save(op, 0, self.state, torch.ones(1, RING_ROWS, RING_WIDTH, dtype=torch.float16))
        return head.id

    def on_disk(self, chunk: ChunkId) -> bool:
        return chunk_written(self.dirs.of(Pool.CONVERSATION), GEOMETRY, chunk)

    def drop(self, *chunks: ChunkId, delete: bool) -> None:
        self.store.drop(DropOp(chunks, delete_files=delete))

    def written(self) -> None:
        """Everything handed to the writer thread so far has ended."""
        self.store._writer_thread.submit(lambda: None).result()

    def step(self) -> None:
        self.store.note_step([0])


@pytest.fixture
def bed(tmp_path):
    bed = Bed(tmp_path)
    yield bed
    for gate in bed.gates:  # a test that failed ends too: the process waits for the writer thread
        gate.set()


def test_a_step_does_not_look_at_every_save_that_waits(bed, monkeypatch):
    gate = bed.hold_the_disk()
    names = [bed.save(f"c{i}") for i in range(300)]
    bed.drop(*names[200:], delete=True)
    asked, done = itertools.count(), Future.done
    monkeypatch.setattr(Future, "done", lambda self: (next(asked), done(self))[1])
    bed.step()
    monkeypatch.undo()
    assert next(asked) == 2  # the oldest write and the oldest deletion
    assert (len(bed.store.writes), len(bed.store.retiring)) == (200, 100)
    gate.set()
    bed.written()
    bed.step()
    assert not bed.store.writes and not bed.store.retiring
    assert [bed.on_disk(n) for n in names] == [True] * 200 + [False] * 100


def test_a_record_that_leaves_ram_keeps_its_place(bed):
    """The order of the ends is the order of the saves, whatever is dropped meanwhile."""
    first = bed.hold_the_disk()
    a, b = bed.save("a"), bed.save("b")
    second = bed.hold_the_disk()
    c = bed.save("c")
    bed.drop(a, delete=False)
    bed.drop(b, delete=True)
    assert a not in bed.store.ram and list(bed.store.writes) == [a, c]
    first.set()
    bed.store.writes[a].result()
    bed.step()
    assert list(bed.store.writes) == [c] and list(bed.store.retiring) == [b]
    second.set()
    bed.written()
    bed.step()
    assert not bed.store.writes and not bed.store.retiring
    assert (bed.on_disk(a), bed.on_disk(b), bed.on_disk(c)) == (True, False, True)


def _break_the_next_write(bed, name: str) -> None:
    """The save's folder cannot be made (a file stands there) and its failure record cannot be written either."""
    chunk_dir = bed.dirs.of(Pool.CONVERSATION).chunk_dir(ChunkId(name))
    chunk_dir.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir.write_text("in the way")
    bed.failures.directory.rmdir()


def test_an_error_in_the_oldest_write_is_raised_at_the_next_step_and_once(bed):
    gate = bed.hold_the_disk()
    _break_the_next_write(bed, "a")
    bed.save("a")
    b = bed.save("b")
    bed.step()  # nothing has ended
    gate.set()
    bed.written()
    with pytest.raises(FileNotFoundError):
        bed.step()
    assert list(bed.store.writes) == [b]
    bed.step()
    assert not bed.store.writes and bed.on_disk(b)


def test_an_error_behind_a_waiting_write_is_raised_when_its_turn_has_come(bed):
    a = bed.save("a")
    _break_the_next_write(bed, "b")
    bed.save("b")
    gate = bed.hold_the_disk()
    bed.save("c")
    bed.store.writes[a].result()
    with pytest.raises(FileNotFoundError):
        bed.store.writes[ChunkId("b")].result()
    with pytest.raises(FileNotFoundError):
        bed.step()
    assert list(bed.store.writes) == [ChunkId("c")]
    gate.set()
    bed.written()
    bed.step()
    assert not bed.store.writes


def test_a_write_the_disk_refuses_stops_nothing(bed):
    """An OSError with its record written: the scheduler learns of it from the record, no step raises."""
    chunk_dir = bed.dirs.of(Pool.CONVERSATION).chunk_dir(ChunkId("a"))
    chunk_dir.parent.mkdir(parents=True)
    chunk_dir.write_text("in the way")
    a, b = bed.save("a"), bed.save("b")
    bed.written()
    bed.step()
    failure, _ = bed.failures.find([b, a])
    assert failure.chunk == a and bed.on_disk(b) and not bed.store.writes


@pytest.mark.parametrize("broken", [False, True])
def test_a_stop_waits_for_the_saves_that_wait(bed, broken):
    gate = bed.hold_the_disk()
    if broken:
        _break_the_next_write(bed, "c5")
    names = [bed.save(f"c{i}") for i in range(20)]
    if not broken:
        bed.drop(names[3], delete=True)
    faults = []

    def stop():
        try:
            bed.store.shutdown()
        except FileNotFoundError as fault:
            faults.append(fault)

    stopping = threading.Thread(target=stop)
    stopping.start()
    stopping.join(0.2)
    assert stopping.is_alive()
    gate.set()
    stopping.join(30)
    assert not stopping.is_alive() and len(faults) == broken
    bed.store._writer_thread.shutdown(wait=True)
    assert [bed.on_disk(n) for n in names] == [i != (5 if broken else 3) for i in range(20)]
