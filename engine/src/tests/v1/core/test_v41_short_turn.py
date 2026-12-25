# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_PP_SHORT_TURN: every turn size from 1 to 5,000 rows, read to its end through the scheduler's own method.

Expected values are arithmetic: the chunks add up to the turn, end at multiples of one size from the prompt's end, none is under
64 rows, and a turn the switch does not name is cut as it was without it."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched import v41_multi_seq as m

BUDGET, SKIP, LONG = 4092, 3072, 3


def read(rows, short, cached=128000):
    me = SimpleNamespace(
        turn_chunks=LONG, short_turn=short, turn_skip_rows=SKIP, token_budget=BUDGET,
        first_left={}, cuts={},
    )
    request = SimpleNamespace(request_id="r", num_tokens=cached + rows)
    at, cuts = cached, []
    while at < request.num_tokens:
        offered = min(BUDGET, request.num_tokens - at)
        take = m.V41SchedulerMultiSeq.prompt_chunk_rows(me, request, at, offered, admission=not cuts)
        assert 0 < take <= offered
        cuts.append(take)
        at += take
    return cuts, "r" in me.first_left


@pytest.mark.parametrize("short", [2, 3, 4])
def test_every_turn_size(short):
    for rows in range(1, 5001):
        cuts, noted = read(rows, short)
        before, noted_before = read(rows, 0)
        assert sum(cuts) == rows
        if not m.SHORT_TURN_MIN <= rows < m.TURN_CHUNK_MIN_TURN:
            assert (cuts, noted) == (before, noted_before)
            continue
        assert before == [rows] and not noted_before
        assert noted and 2 <= len(cuts) <= short and min(cuts) >= 64
        assert len(set(cuts[1:])) == 1 and cuts[1] % 64 == 0 and cuts[0] <= cuts[1] + 64
    assert read(877, short)[0] == {2: [429, 448], 3: [237, 320, 320], 4: [109, 256, 256, 256]}[short]


@pytest.mark.parametrize("value", ["1", "9", "-1", "two"])
def test_bad_values_are_refused(monkeypatch, value):
    monkeypatch.setenv(m.TURN_CHUNKS_KNOB, "3")
    monkeypatch.setenv(m.SHORT_TURN_KNOB, value)
    with pytest.raises(ValueError, match=m.SHORT_TURN_KNOB):
        m.short_turn_chunks()


def test_it_is_a_rule_of_the_turn_chunks(monkeypatch):
    monkeypatch.setenv(m.SHORT_TURN_KNOB, "2")
    monkeypatch.setenv(m.TURN_CHUNKS_KNOB, "0")
    with pytest.raises(ValueError, match=m.TURN_CHUNKS_KNOB):
        m.short_turn_chunks()
    monkeypatch.setenv(m.TURN_CHUNKS_KNOB, "3")
    assert m.short_turn_chunks() == 2
    monkeypatch.delenv(m.SHORT_TURN_KNOB)
    assert m.short_turn_chunks() == 0
