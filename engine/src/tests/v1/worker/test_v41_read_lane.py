# SPDX-License-Identifier: Apache-2.0
"""v41_read_lane.py on random streams of steps: every board runs the real ReadLane, Seat and Shelf over a stand-in runner.

The runner writes a value of its own into every attribute a forward sets, as rounds and chunks do in the engine, and complains when it
finds another one's. The stream is made with ``Lanes`` alone, as the engine makes it. Each broken version must be found."""

from __future__ import annotations

import random
from types import SimpleNamespace as NS

import pytest
import torch

from vllm import envs, forward_context
from vllm.models.deepseek_v41 import multi_rows, run_ahead
from vllm.models.deepseek_v41.parts import Progress
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.v41_read_slices import WHOLE, Cut, Empty, Lane, Lanes, Part, Uncut
from vllm.v1.core.sched.v41_store import Chunk, DropOp, MarkSaveOp, SaveOp, Tier
from vllm.v1.worker.gpu import v41_read_lane as lane_file

SHARED = ("metadata", "valid", "topk", "export", "angles")
LAG = {3: (1, 2), 5: (2, 1, 1, 2)}


class Wrong(AssertionError):
    pass


class State(NS):
    def _replace(self, **new):
        return State(**{**vars(self), **new})


class Handoff:
    """ChunkHandoff's rules of order, and no bytes."""

    def __init__(self, rounds, lane, max_rows, own_copy):
        self.me, self.boards = rounds.pp.rank_in_group, rounds.pp.world_size
        self.wire, self.out = rounds.wires[self.me], rounds.wires[self.me + 1]
        self.bulk_take = object() if self.me else None
        self.bulk_send = object() if self.me + 1 < self.boards else None
        self.waits = None

    def expect(self, schedule):
        if self.waits is not None or not self.me:
            raise Wrong("a second chunk is expected in one landing place")
        self.waits = schedule

    def poll(self):
        pass

    def take(self, schedule):
        if self.waits is not schedule or not self.wire or self.wire.pop(0) != name(schedule):
            raise Wrong("a chunk begins whose rows are not here")
        self.waits = None
        return IntermediateTensors({})

    def send(self, schedule, output):
        if output != ("rows", name(schedule)):
            raise Wrong("another forward's rows are sent")
        self.out.append(name(schedule))

    def close(self):
        pass


def name(schedule):
    return next(iter(schedule.num_scheduled_tokens))


class Runner:
    """One board: what a forward writes for itself, and what it finds at its next layer."""

    def __init__(self, board, boards, pieces, log):
        self.board, self.last, self.pieces, self.log = board, board == boards - 1, pieces, log
        self.max_num_reqs, self.max_num_tokens, self.device = 8, 32, torch.device("cpu")
        self.input_buffers = NS(dummy_positions=None, tag="rounds")
        self.block_tables = NS(
            input_block_tables=[torch.zeros(2)], input_block_table_ptrs=torch.zeros(1), slot_mappings=torch.zeros(2),
            _make_ptr_tensor=lambda ts: torch.ones(1), gather_block_tables=self._gather,
        )
        self.round_tables = self.block_tables.input_block_tables
        self.intermediate_tensors = IntermediateTensors({"hidden": torch.zeros(40)}) if board else None
        self.inner = NS(
            step_rope=None, engram_io="rounds" if not board else None, window_rope=torch.zeros(1), v41_plan=None,
            _v41_skip_layer=None, _v41_has_metadata=False, _v41_shared=NS(**dict.fromkeys(SHARED)),
            chunk_engram_io=lambda: None if board else "chunks",
        )
        self.v41_multi_seq = NS(selected=(), plan=None, state=NS(group_plan=None, v41_store_worker=None), bind=self._bind)
        self.mixed_prefill_timer = NS(active=None)
        self.execute_model_state = None
        self.bound = 0
        self.ring = 0  # turns of the ring of sampled tokens
        self.moved: list[str] = []
        self.pieces_held: set[str] = set()  # the store's
        self.unsampled: list[str] = []  # saves of the last board, until the step that samples them has ended
        self.hook = None

    def get_model(self):
        return NS(model=self.inner)

    def _bind(self, slot):
        self.bound = slot

    def _gather(self, idx, num_reqs_padded):
        if self.block_tables.input_block_tables is not self.round_tables:
            raise Wrong("the drafter's block table is written where the drafter does not read it")
        self.log.append((self.board, "table", idx))

    def postprocess_num_computed_tokens(self, batch):
        self.moved.append(batch.idx_mapping)

    def _mine(self):
        """Every place a forward sets for itself."""
        slots = self.v41_multi_seq
        return [
            (forward_context, "_forward_context"), (run_ahead, "_step"), (multi_rows, "_STEP"),
            (self.inner, "_v41_skip_layer"), (self.inner, "_v41_has_metadata"),
            *((self.inner._v41_shared, n) for n in SHARED), (slots, "selected"), (slots, "plan"),
        ]

    def execute_model(self, schedule, handed):
        """A round, a small prompt step or an empty step: from its start to its end, nothing between."""
        self.ring += 1
        for op in schedule.v41_store_ops or ():
            if not isinstance(op, DropOp):
                raise Wrong("a save comes without its chunk")
            if not set(op.chunks) <= self.pieces_held:
                raise Wrong("a drop overtakes the save it follows")
            if set(op.chunks) & set(self.unsampled):
                raise Wrong("a drop while the drafter's pages of the save are still to come")
            self.pieces_held -= set(op.chunks)
        if not schedule.num_scheduled_tokens:
            return "empty"
        for place in ((forward_context, "_forward_context"), (run_ahead, "_step"), (multi_rows, "_STEP"), (self.inner, "_v41_skip_layer")):
            if getattr(*place) is not None:
                raise Wrong(f"a round finds a chunk's {place[1]}")
        if self.input_buffers.tag != "rounds" or self.inner.engram_io == "chunks" or self.block_tables.input_block_tables is not self.round_tables:
            raise Wrong("a round writes a chunk's own buffers")
        for owner, attribute in self._mine():
            setattr(owner, attribute, ("round", name(schedule)))
        self.bound = next(iter(schedule.v41_slots.values()))
        self.hook(("rows", name(schedule)))
        for owner, attribute in self._mine()[:4]:
            setattr(owner, attribute, None)  # contexts end
        self.log.append((self.board, "round", name(schedule)))
        self.execute_model_state = State(input_batch=NS(idx_mapping=name(schedule)), advanced=False)
        return None

    def execute_parts(self, schedule, handed, *, halves):
        me, pieces = name(schedule), self.pieces[name(schedule)][self.board]
        if (handed is None) != (self.board == 0):
            raise Wrong("the rows of the board before")
        if self.input_buffers.tag != "chunks":
            raise Wrong("a chunk writes the rounds' buffers")
        if schedule.finished_req_ids:
            raise Wrong("requests that ended wait with a chunk")
        slot = self.bound = next(iter(schedule.v41_slots.values()))
        for owner, attribute in self._mine():
            setattr(owner, attribute, ("chunk", me))
        yield Progress(0, pieces)
        for i in range(1, pieces + 1):
            for owner, attribute in self._mine():
                if getattr(owner, attribute) != ("chunk", me):
                    raise Wrong(f"piece {i} of {me} finds {attribute} = {getattr(owner, attribute)}")
            if self.bound != slot or self.input_buffers.tag != "chunks":
                raise Wrong("a chunk goes on in another chat's slot or buffers")
            self.log.append((self.board, me, i))
            if i < pieces:
                yield Progress(i, pieces)
        self.hook(("rows", me))
        for op in schedule.v41_store_ops or ():
            made = {c.id for c in (*op.new, op.head)}
            self.pieces_held |= made
            self.unsampled = sorted(made)
        for owner, attribute in self._mine()[:4]:
            setattr(owner, attribute, None)
        self.execute_model_state = State(input_batch=NS(idx_mapping=me, num_reqs_after_padding=1), advanced=False)


class Rounds:
    """LeanHandoff's place."""

    def __init__(self, board, boards, wires):
        self.pp, self.tp, self.wires = NS(rank_in_group=board, world_size=boards), NS(rank_in_group=0, world_size=4), wires

    def execute(self, schedule, run_model, overlap):
        return run_model(schedule, None)

    def forward_launched(self, output):
        if output[1][0] != "r":
            raise Wrong("a chunk leaves the rounds' way")

    def close(self):
        pass


def save(kind, number):
    piece = lambda n: Chunk(f"p{number}.{n}", 0, 1, Tier.RAM, "pool")
    return kind("entry", 0, 1, 0, 0, (), (piece(0), piece(1)), piece("head"))


def schedule(step, chat=None, rows=0, slot=0, ended=(), ops=()):
    out = SchedulerOutput.make_empty()
    if chat is not None:
        out.num_scheduled_tokens, out.total_num_scheduled_tokens, out.v41_slots = {chat: rows}, rows, {chat: slot}
    else:
        out.v41_slots = {}
    out.finished_req_ids, out.v41_read, out.v41_store_ops = set(ended), step, tuple(ops)
    return out


def stream(boards, seed, steps=70):
    """Steps, and each chunk's pieces a board."""
    luck, lanes = random.Random(seed), Lanes(boards, LAG[boards])
    pieces, out, number, kept = {}, [], 0, []
    for at in range(steps):
        # The engine drops what it saved whenever it likes, in any step: also while the save's chunk waits, or has not begun.
        gone, kept = (kept[:1], kept[1:]) if luck.random() < 0.3 else ([], kept)
        drops = [DropOp(gone[0], luck.random() < 0.5)] if gone else []
        kind = luck.random()
        if at >= steps - 30 and lanes.empty():
            break
        if kind < 0.45:
            out.append(schedule(Uncut(), f"r{at}", luck.choice([1, 6, 8]), luck.randint(4, 7), ops=drops))
        elif kind < 0.55:
            out.append(schedule(Empty(), ended=[f"r{at - 3}"], ops=drops))
        elif kind < 0.62 and lanes.empty():
            chat = f"c{at}"
            pieces[chat] = [luck.randint(1, 14) for _ in range(boards)]
            out.append(schedule(Uncut(), chat, 20, luck.randint(0, 3), ops=drops))
        else:
            enter = None
            if at < steps - 30 and not lanes.waits_to_enter(Lane.READ) and luck.random() < 0.7:
                chat = f"c{at}"
                pieces[chat] = [luck.randint(1, 28) for _ in range(boards)]
                cuts = tuple(luck.randint(1, 9) for _ in range(boards))  # also more parts than pieces
                enter = Cut(number, chat, luck.randint(0, 3), 20, cuts, Lane.READ, False, False)
                if luck.random() < 0.6:
                    made = save(luck.choice([SaveOp, MarkSaveOp]), number)
                    drops.append(made)
                    names = [c.id for c in (*made.new, made.head)]
                    kept += [tuple(names[:1]), tuple(names[1:])] if luck.random() < 0.5 else [tuple(names)]
                number += 1
            parts = WHOLE if luck.random() < 0.1 else luck.randint(1, 3)
            works, gone = lanes.advance(enter, parts)
            answer = next((b for b, w in enumerate(works) if w is not None), 0)
            step = Part(enter, parts, None if gone is None else gone.number, answer)
            out.append(schedule(step, *((enter.chat, 20, enter.slot) if enter else ()), ended=[f"r{at - 3}"], ops=drops))
    while not lanes.empty():
        works, gone = lanes.advance(None, WHOLE)
        answer = next((b for b, w in enumerate(works) if w is not None), 0)
        out.append(schedule(Part(None, WHOLE, None if gone is None else gone.number, answer)))
    out.append(schedule(Empty()))  # drops that waited run in the step behind the last chunk
    return out, pieces


class Tagged:
    def __init__(self, *args):
        self.tag = "chunks"


def play(monkeypatch, boards, seed):
    monkeypatch.setattr(lane_file, "ChunkHandoff", Handoff)
    monkeypatch.setattr(lane_file, "PartDone", lambda: "part done")
    monkeypatch.setattr(lane_file, "InputBuffers", Tagged)
    monkeypatch.setattr(envs, "VLLM_V41_READ_SLICES", "30", raising=False)
    steps, pieces = stream(boards, seed)
    log, wires = [], [[] for _ in range(boards + 1)]
    names = {s.v41_read.enter.number: s.v41_read.enter.chat for s in steps if isinstance(s.v41_read, Part) and s.v41_read.enter}
    here = []
    for b in range(boards):
        runner = Runner(b, boards, pieces, log)
        lanes = lane_file.ReadLane(Rounds(b, boards, wires), runner, 32)
        runner.hook = lanes.forward_launched
        here.append((runner, lanes))
    sampled = []
    ops = [op for s in steps for op in s.v41_store_ops]
    left = {c.id for op in ops if isinstance(op, SaveOp) for c in (*op.new, op.head)} - {c for op in ops if isinstance(op, DropOp) for c in op.chunks}
    for step in steps:
        answers = [lanes.execute(step, runner.execute_model, None) for runner, lanes in here]
        read = step.v41_read
        if isinstance(read, Part) and read.out is None:
            if answers != ["part done" if b == read.answer else None for b in range(boards)]:
                raise Wrong(f"answers {answers}")
            if any(runner.execute_model_state is not None for runner, _ in here):
                raise Wrong("a step that samples nothing leaves something to sample")
            continue
        if isinstance(read, Empty):
            continue
        who = names[read.out] if isinstance(read, Part) else name(step)
        for b, (runner, _) in enumerate(here):
            state, runner.execute_model_state = runner.execute_model_state, None
            runner.unsampled = []
            if state is None or state.input_batch.idx_mapping != who:
                raise Wrong(f"board {b} samples {state}, not {who}")
            if state.advanced != (who[0] == "c" and b + 1 < boards):
                raise Wrong("the chat's position is moved twice or never")
        sampled.append(who)
    for b, (runner, lanes) in enumerate(here):
        if runner.ring != len(steps):
            raise Wrong(f"board {b} turned the ring {runner.ring} times in {len(steps)} steps")
        for chat, n in pieces.items():
            if [i for board, c, i in log if board == b and c == chat] != list(range(1, n[b] + 1)):
                raise Wrong(f"board {b} did not run every piece of {chat} once, in order")
        if (runner.moved if b + 1 < boards else [c for board, k, c in log if k == "table"]) != list(pieces):
            raise Wrong("positions or tables in the wrong order")
        if runner.pieces_held != left:
            raise Wrong("a drop is lost")
        if lanes.schedules or lanes.ended or lanes.drops or not isinstance(lanes.seat.now, lane_file.Free):
            raise Wrong("something is left behind")
    # Rounds ran between two pieces of one chunk.
    first = [(c, i) for board, c, i in log if board == 0]
    return any(a[0][0] == "c" and b[0] == "round" for a, b in zip(first, first[1:]))


@pytest.fixture(autouse=True)
def clean():
    yield
    forward_context._forward_context = run_ahead._step = multi_rows._STEP = None


@pytest.mark.parametrize("boards", [3, 5])
def test_random_streams(monkeypatch, boards):
    assert sum(play(monkeypatch, boards, seed) for seed in range(150)) > 100


def _broken(kind, monkeypatch):
    lane, seat, shelf = lane_file.ReadLane, lane_file.Seat, lane_file.Shelf
    if kind.startswith("not put by: "):
        lost, places = kind.removeprefix("not put by: "), seat._shared_places
        monkeypatch.setattr(seat, "_shared_places", lambda self: [p for p in places(self) if p[1] != lost])
    elif kind == "slot not bound again":
        monkeypatch.setattr(seat, "go_on", lambda self: (self.now.own.swap(), self.now.shared.swap()))
    elif kind == "buffers kept at a stop":
        swap = shelf.swap
        monkeypatch.setattr(shelf, "swap", lambda self: None if (self.places[0][1] == "input_buffers") else swap(self))
    elif kind == "small step taken for the chunk's":
        monkeypatch.setattr(lane, "forward_launched", lambda self, output: self.seat.launched(output) if isinstance(self.seat.now, lane_file.Under) else self.rounds.forward_launched(output))
    elif kind == "a chunk sent to a board where one waits to begin":
        monkeypatch.setattr(Lanes, "_blocked", lambda self, board, place: False)
    elif kind == "drops at once":
        monkeypatch.setattr(lane, "_with_drops_due", lambda self, s: s)
    elif kind == "drops wait only for a chunk that has begun":
        real = lane_file.pieces_to_come
        def begun(self, s, wait=lane._with_drops_due):
            now = self.seat.now
            monkeypatch.setattr(lane_file, "pieces_to_come", lambda all_: real([now.schedule] if isinstance(now, lane_file.Under) else []))
            return wait(self, s)
        monkeypatch.setattr(lane, "_with_drops_due", begun)
    elif kind == "drops that waited are forgotten":
        def forget(self, s, wait=lane._with_drops_due):
            self.drops = []
            return wait(self, s)
        monkeypatch.setattr(lane, "_with_drops_due", forget)
    elif kind == "ended requests wait with the chunk":
        split = lane_file.split_schedule
        monkeypatch.setattr(lane_file, "split_schedule", lambda o: (split(o)[0], o))
    elif kind == "position moved when sampled only":
        def end(self, number, real=lane._end):
            real(self, number)
            self.ended[number] = self.ended[number]._replace(advanced=False)
        monkeypatch.setattr(lane, "_end", end)
    elif kind == "a part one piece short":
        run = seat._run
        monkeypatch.setattr(seat, "_run", lambda self, part, of: run(self, part, of) if part == of else run(self, part - 1 or 1, of))


FOUND = [
    *(f"not put by: {n}" for n in ("_forward_context", "_step", "_STEP", "_v41_skip_layer", "_v41_has_metadata", *SHARED, "selected", "plan")),
    "slot not bound again", "buffers kept at a stop", "small step taken for the chunk's", "a chunk sent to a board where one waits to begin",
    "drops at once", "drops wait only for a chunk that has begun", "drops that waited are forgotten",
    "ended requests wait with the chunk", "position moved when sampled only",
]


@pytest.mark.parametrize("kind", FOUND)
def test_a_broken_lane_is_found(monkeypatch, kind):
    _broken(kind, monkeypatch)
    with pytest.raises((Wrong, RuntimeError)):
        for seed in range(150):
            play(monkeypatch, 3, seed)


def test_a_passing_lane_is_refused(monkeypatch):
    monkeypatch.setattr(lane_file, "ChunkHandoff", Handoff)
    monkeypatch.setattr(envs, "VLLM_V41_READ_SLICES", "30", raising=False)
    runner = Runner(0, 3, {"c": [1, 1, 1]}, [])
    lanes = lane_file.ReadLane(Rounds(0, 3, [[] for _ in range(4)]), runner, 32)
    cut = Cut(0, "c", 0, 20, (1, 1, 1), Lane.TURN, True, False)
    with pytest.raises(RuntimeError, match="no passing lane"):
        lanes.execute(schedule(Part(cut, 1, None, 0), "c", 20, 0), runner.execute_model, None)
