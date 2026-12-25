# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_ALIGN_MANY: the switch, its limits and what it needs.

What it does to the order of reads was replayed through the real engine loop, not here."""

import pytest

from vllm import envs
from vllm.v1.core.sched import v41_multi_seq as m

MANY = m.ALIGN_MANY_KNOB


def test_off_by_default_and_not_part_of_the_graph_key(monkeypatch):
    monkeypatch.delenv(MANY, raising=False)
    assert not m.align_many_requested()
    monkeypatch.setenv(MANY, "1")
    assert m.align_many_requested() and envs.is_set(MANY)
    assert MANY not in envs.compile_factors()


def test_it_needs_the_bursts(monkeypatch):
    monkeypatch.setenv(m.KNOB, "1")
    monkeypatch.setenv(MANY, "1")
    monkeypatch.setenv(m.ALIGN_BURSTS_KNOB, "0")
    with pytest.raises(ValueError, match=m.ALIGN_BURSTS_KNOB):
        m.multi_seq_requested()
    monkeypatch.setenv(m.ALIGN_BURSTS_KNOB, "1")
    assert m.multi_seq_requested()


@pytest.mark.parametrize("value", ["2", "yes", ""])
def test_bad_values_are_refused(monkeypatch, value):
    monkeypatch.setenv(MANY, value)
    with pytest.raises(ValueError):
        m.align_many_requested()
