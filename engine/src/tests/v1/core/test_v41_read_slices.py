# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_SLICES: the order of steps, its switches and its refusals, without an engine.

Expected values are the rules themselves (v41_read_slices.py) and arithmetic with the layouts' layer times. The random
traffic through the real scheduler, block pool, store and engine loop is a test of its own,
not part of this tree."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched import v41_multi_seq as m
from vllm.v1.core.sched import v41_read_slices as rs
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler


def order(boards=3, ms=30, calm=60.0):
    return rs.ReadSlices(rs.LAYOUTS[boards], ms, calm)


def view(step=100, writers=(), reader=None, open=2, now=0.0):
    return rs.View(step, tuple(rs.Writer(c, e) for c, e in writers), reader, open, now)


# -- switches ------------------------------------------------------------------
def test_the_switch_takes_three_values():
    assert [rs.part_ms(v) for v in ("0", "15", "30")] == [0, 15, 30]
    for bad in ("", "1", "31", "on", " 30"):
        with pytest.raises(ValueError, match=rs.KNOB):
            rs.part_ms(bad)


def test_company_file_takes_two_words():
    for slices in (0, 1):
        for groups in (0, 1):
            want = rs.Company(bool(slices), bool(groups))
            assert rs.read_company(f"slices={slices} groups={groups}\n") == want
            assert rs.read_company(f"groups={groups}\nslices={slices}") == want
    for bad in ("", "slices=1", "slices=1 slices=1", "slices=1 groups=2", "slices=1 groups=0 x=1", "slices = 1 groups=0",
                "slices=1 slices=0 groups=1"):
        with pytest.raises(ValueError, match=rs.COMPANY_KNOB):
            rs.read_company(bad)


def test_company_file_is_read_by_add_request_only_while_none_is_open(tmp_path, monkeypatch):
    path = tmp_path / "company"
    path.write_text("slices=0 groups=1")
    monkeypatch.setenv(rs.COMPANY_KNOB, str(path))
    me = SimpleNamespace(v41_company=None, _v41_slices=order())
    Scheduler._v41_read_company(me)
    assert me.v41_company == rs.Company(False, True) and not me._v41_slices.enabled
    assert (tmp_path / "company.taken").read_text().split() == ["slices=0", "groups=1"]
    path.write_text("slices=1 groups=1")
    Scheduler._v41_read_company(me)
    assert me._v41_slices.enabled
    # a switch that is off at the start stays off
    off = SimpleNamespace(v41_company=None, _v41_slices=None)
    Scheduler._v41_read_company(off)
    assert off._v41_slices is None and off.v41_company.slices

    reads = []
    book = SimpleNamespace(
        requests={}, connector=None, log_stats=False, _v41_read_company=lambda: reads.append(len(book.requests)),
        _enqueue_waiting_request=lambda r: None,
    )
    for name in "ab":
        Scheduler.add_request(book, SimpleNamespace(request_id=name, resumable=False))
    assert reads == [0]
    monkeypatch.delenv(rs.COMPANY_KNOB)
    path.unlink()
    Scheduler._v41_read_company(me)  # no file named: nothing read


# -- the layouts ------------------------------------------------------------------
@pytest.mark.parametrize("boards", [3, 5])
@pytest.mark.parametrize("ms", [15, 30])
def test_parts_follow_the_layer_times(boards, ms):
    layout = rs.LAYOUTS[boards]
    parts = layout.parts(4092, ms, None)
    for n, layers, layer in zip(parts, layout.layers, layout.layer_ms, strict=True):
        assert 1 <= n <= layers * 30 // ms
        assert layers * layer / n <= 1.35 * ms  # no part much longer than asked for
    assert layout.parts(877, ms, None) <= parts
    # a chunk that stops behind layer 20 has one empty part on the boards behind it
    short = layout.parts(4092, ms, rs.LAYERS_WHEN_SKIPPED)
    starts = [sum(layout.layers[:b]) for b in range(boards)]
    assert [n for n, start in zip(short, starts) if start >= 21] == [1] * sum(s >= 21 for s in starts)
    assert sum(layout.layers) == 40


GOOD = dict(partition="14,14,12", bulk="1", hop6=True, one_split=False, stream_wait=False, v2_runner=True,
            async_scheduling=False)
FIVE = dict(GOOD, partition="8,6,14,8,4", one_split=True, stream_wait=True)


def test_a_server_that_may_start():
    assert rs.start_problems(3, **GOOD) == [] == rs.start_problems(5, **FIVE)


@pytest.mark.parametrize(
    "boards, change, names",
    [
        (3, {"bulk": "0"}, "PP_BULK"), (3, {"bulk": "check"}, "PP_BULK"), (3, {"hop6": False}, "PP_HOP6"),
        (3, {"partition": None}, "PARTITION"), (3, {"partition": "13,14,13"}, "PARTITION"),
        (3, {"v2_runner": False}, "runner"), (3, {"async_scheduling": True}, "async"),
        (5, {"one_split": False}, "ONE_SPLIT"), (5, {"stream_wait": False}, "HOP_STREAM_WAIT"),
        (2, {}, "stages"), (4, {}, "stages"),
    ],
)
def test_a_server_that_may_not(boards, change, names):
    (problem,) = rs.start_problems(boards, **{**(FIVE if boards == 5 else GOOD), **change})
    assert names in problem


# -- the lanes ----------------------------------------------------------------------
def test_a_chunk_begins_on_the_next_board_after_the_lag():
    for boards, layout in rs.LAYOUTS.items():
        for ms, lag in layout.lag.items():
            lanes = rs.Lanes(boards, lag)
            cut = rs.Cut(0, "a", 0, 4092, layout.parts(4092, ms, None), rs.Lane.READ, True, False)
            first, last, n = {}, {}, 0
            out = None
            while out is None:
                works, out = lanes.advance(cut if n == 0 else None, 1)
                for b, w in enumerate(works):
                    if w is not None:
                        first.setdefault(b, n)
                        last[b] = n
                        assert (w.first, w.end) == (n - first[b], n - first[b] + 1)
                n += 1
            assert out is cut and lanes.empty()
            assert [first[b + 1] - last[b] for b in range(boards - 1)] == list(lag)
            assert [last[b] - first[b] + 1 for b in range(boards)] == list(cut.parts)


def test_a_small_step_goes_uncut_and_never_as_a_cut():
    with pytest.raises(rs.Fault):
        rs.Cut(0, "a", 0, rs.SMALL, (1, 1, 1), rs.Lane.READ, True, False)
    s = order()
    s.send_part(s.cut("a", 0, 1000, None, False, False), 1)
    s.send_uncut(("b",), rs.SMALL, None)
    with pytest.raises(rs.Fault, match="uncut chunk of 9 rows"):
        s.send_uncut(("b",), rs.SMALL + 1, None)
    with pytest.raises(rs.Fault, match="while a chunk of it is in a lane"):
        s.send_uncut(("a",), 5, "a")


def test_a_small_step_waits_for_its_chats_chunks_and_for_saves():
    s = order()
    s.send_part(s.cut("a", 0, 4092, None, False, False), 1)
    writers = [("w", 0)]
    s.known.add("w")
    s.owed.clear()
    assert s.choose(view(writers=writers, reader=rs.Reading("b", 5))) == rs.SendSmall("b")
    assert s.choose(view(writers=writers, reader=rs.Reading("a", 5))) == rs.SendPart(None, 1)
    assert s.small_may_go(None)
    t = order()
    t.send_part(t.cut("a", 0, 4092, None, True, True), 1)  # the workers save behind it
    assert not t.small_may_go("b") and not t.small_may_go(None)


# -- the order ----------------------------------------------------------------------------
def test_nobody_else_busy_is_today():
    s = order()
    assert s.choose(view(reader=rs.Reading("a", 4092), open=1)) == rs.Today()
    for _ in range(3):
        s.send_uncut(("a",), 4092, None)
    assert s.choose(view(reader=rs.Reading("a", 4092), open=1)) == rs.Wait()  # one step a board, as today


def test_a_lone_read_is_cut_for_a_minute_after_company():
    lone = dict(reader=rs.Reading("a", 4092), open=1)
    s = order()
    s.choose(view(reader=None, open=2, now=1000.0))
    assert s.choose(view(**lone, now=1060.0)) == rs.SendPart(rs.Reading("a", 4092), 1)
    assert s.choose(view(**lone, now=1060.5)) == rs.Today()
    never = order(calm=0.0)
    never.choose(view(reader=None, open=2, now=1000.0))
    assert never.choose(view(**lone, now=1000.0)) == rs.Today()


def test_a_file_that_says_no_keeps_today_and_lets_the_lanes_run_empty():
    s = order()
    s.enabled = False
    beside = view(writers=[("w", 0)], reader=rs.Reading("a", 4092))
    assert s.choose(beside) == rs.Today()
    s.enabled = True
    assert s.choose(beside) == rs.SendRound("w")


@pytest.mark.parametrize("boards", [3, 5])
def test_a_round_keeps_the_rings_distance(boards):
    """The step that sampled had number 100: the next round has number 100 + boards, and the empty steps before
    it are sent without waiting for an answer."""
    s = order(boards)
    s.known.add("w")
    s.owed.append("w")
    s.send_part(s.cut("a", 0, 4092, None, False, False), 1)
    sent = []
    for step in range(101, 101 + boards):
        choice = s.choose(view(step=step, writers=[("w", 100 + boards)], reader=None))
        sent.append(choice)
        if choice == rs.SendEmpty():
            s.send_empty()
    assert sent == [rs.SendEmpty()] * (boards - 1) + [rs.SendRound("w")]


def test_empty_steps_do_not_wait_for_an_answer():
    """Three steps are out, the limit beside one writer; the empty steps that keep the distance still go."""
    s = order()
    s.known.add("w")
    s.owed.append("w")
    s.send_uncut(("v",), 6, None)
    for chat in "ab":
        s.send_part(s.cut(chat, 0, 4092, None, False, False), 1)
    assert s.choose(view(step=101, writers=[("w", 103)])) == rs.SendEmpty()
    s.send_empty()
    assert s.choose(view(step=102, writers=[("w", 103)])) == rs.SendEmpty()
    s.send_empty()
    assert s.choose(view(step=103, writers=[("w", 103)])) == rs.Wait()


def test_one_round_of_every_writer_between_two_parts():
    s = order()
    writers = [("v", 0), ("w", 0)]
    reader = rs.Reading("a", 4092)
    seen = []
    for step in range(100, 130):
        choice = s.choose(view(step=step, writers=writers, reader=reader))
        if isinstance(choice, rs.Wait):
            s.answered()
        elif isinstance(choice, rs.SendRound):
            s.send_uncut((choice.chat,), 6, None)
            seen.append(choice.chat)
        else:
            enter = s.cut("a", 0, 4092, None, False, False) if choice.enter else None
            s.send_part(enter, choice.parts)
            seen.append("part")
    text = " ".join(seen)
    assert text.count("part") >= 5
    for between in text.split("part")[1:-1]:
        assert sorted(between.split()) == ["v", "w"]


def test_a_set_back_waits_for_lanes_and_answers():
    s = order()
    with pytest.raises(rs.Fault, match="nothing to drain"):
        s.drain()
    s.send_part(s.cut("a", 0, 4092, None, True, False), 1)
    s.drain()
    here = view(writers=[("w", 0)], reader=rs.Reading("b", 4092))
    seen = []
    while (choice := s.choose(here)) != rs.Today():
        seen.append(choice)
        if isinstance(choice, rs.Wait):
            s.answered()
        else:
            s.send_part(None, choice.parts)
        assert len(seen) < 20
    assert rs.SendPart(None, rs.WHOLE) in seen and s.lanes.empty() and not s.flight and not s.draining


@pytest.mark.parametrize("said", [True, False])
def test_the_company_file_says_no_and_blocks_run_short(said, monkeypatch):
    """The real scheduler, two chats of one full block each, no third block. Each needs one more: the second chat is
    set back in that very step, as without slices. Only while slices are in use does the step wait for the answers."""
    scheduler = create_scheduler(num_blocks=3, max_num_seqs=2)
    chats = create_requests(2, num_tokens=16, max_tokens=9)
    for chat in chats:
        scheduler.add_request(chat)
    first = scheduler.schedule()
    assert first.total_num_scheduled_tokens == 32
    ids = [chat.request_id for chat in chats]
    scheduler.update_from_output(first, ModelRunnerOutput(
        req_ids=ids, req_id_to_index={r: k for k, r in enumerate(ids)}, sampled_token_ids=[[7], [7]], logprobs=None,
        prompt_logprobs_dict={}, pooler_output=[],
    ))
    s = scheduler._v41_slices = order()
    s.enabled = said
    s.send_uncut(("w",), 6, None)  # one step is out
    monkeypatch.setattr(scheduler, "_v41_seal", lambda out: None)  # there are no V4.1 slots here
    scheduler.schedule()
    assert s.draining == said
    assert [chat.num_preemptions for chat in chats] == ([0, 0] if said else [0, 1])


def test_an_answer_to_no_step_is_a_fault():
    with pytest.raises(rs.Fault):
        order().answered()


# -- the scheduler's side ------------------------------------------------------------------------
def test_a_steps_answer_comes_with_the_last_part():
    entry, later = SchedulerOutput.make_empty(), SchedulerOutput.make_empty()
    later.v41_read = rs.Part(None, 1, 7, 2)
    middle = SchedulerOutput.make_empty()
    middle.v41_read = rs.Part(None, 1, None, 0)
    me = SimpleNamespace(_v41_entered={7: entry}, _v41_writes={7: frozenset({3})})
    got, samples = Scheduler.v41_answer_of(me, middle)
    assert not samples and got.total_num_scheduled_tokens == 0 and 7 in me._v41_entered
    assert Scheduler.v41_answer_of(me, later) == (entry, True)
    assert not me._v41_entered and not me._v41_writes


def test_blocks_a_chunk_still_fills():
    """The same text asked twice: the pool gives the first chat's blocks before they are written."""
    me = SimpleNamespace(_v41_writes={4: frozenset({20, 21, 22})})
    blocks = lambda *ids: SimpleNamespace(blocks=([SimpleNamespace(block_id=i) for i in ids],))  # noqa: E731
    assert Scheduler._v41_unwritten(me, blocks(0, 19, 20))
    assert not Scheduler._v41_unwritten(me, blocks(0, 18, 19))
    slices = order()
    slices.send_part(slices.cut("a", 0, 4092, None, False, False), 1)
    policy = SimpleNamespace(slices=slices)
    hold = m.V41SchedulerMultiSeq.hold_small
    assert hold(policy, 1, True) and not hold(policy, 1, False)
    assert not hold(policy, 9, True)  # it goes through the lanes, behind the chunk


def test_a_chat_goes_on_where_one_ended_whose_chunk_is_still_cut():
    ended = SimpleNamespace(tokens=list(range(5000)), num_computed_tokens=4992)
    policy = SimpleNamespace(held={"old": ended}, slots=SimpleNamespace(record_sessions=True, ring_reach=128))
    waits = lambda tokens: m.V41SchedulerMultiSeq._awaits_held(policy, SimpleNamespace(tokens=tokens))  # noqa: E731
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(m, "_tokens_of", lambda r: r.tokens)
        assert waits(list(range(5000)) + [1, 2])
        assert not waits(list(range(100)) + [9] * 6000)
        policy.held = {}
        assert not waits(list(range(5000)))


@pytest.mark.parametrize("restored", [False, True])
def test_which_blocks_a_chunk_fills(restored):
    """160 rows from row 32: blocks 2 to 11 of 16 rows. A chunk that starts from the store fills those before it too."""
    cut = rs.Cut(3, "a", 0, 160, (1, 1, 1), rs.Lane.READ, True, False)
    left = SimpleNamespace(
        num_scheduled_tokens={"a": 160}, v41_slots={"a": 0}, v41_store_ops=(), preempted_req_ids=set(),
        scheduled_new_reqs=[SimpleNamespace(v41_store_restore="entry" if restored else None)],
    )
    group = SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))
    me = SimpleNamespace(
        v41_multi_seq=SimpleNamespace(seal=lambda *a: (rs.Part(cut, 1, None, 0), None)),
        requests={"a": SimpleNamespace(num_computed_tokens=32)}, _v41_entered={}, _v41_writes={},
        kv_cache_manager=SimpleNamespace(
            kv_cache_config=SimpleNamespace(kv_cache_groups=[group]), get_block_ids=lambda chat: ([100 + k for k in range(13)],)
        ),
    )
    Scheduler._v41_seal(me, left)
    assert me._v41_writes == {3: frozenset(range(100 if restored else 102, 112))}
