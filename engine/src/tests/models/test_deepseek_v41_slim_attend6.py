# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_SLIM_ATTEND6: which launch a layer's attention takes, and what reaches its library. No card."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.model_executor.kernels import v41slima_bind as slima
from vllm.models.deepseek_v41 import six_rows


@pytest.fixture
def seen(monkeypatch):
    """The library's own entry, v41dk23's operator, and a card that says it is sm_70."""
    calls = []

    def entry(places, rows, ratio, insert, stream):
        calls.append(([places[i] for i in range(12)], rows, ratio, insert))
        return 0

    monkeypatch.setattr(slima, "_library", lambda: SimpleNamespace(slim_attend6=entry))
    monkeypatch.setattr(torch.ops, "v41dk23", SimpleNamespace(attend6=lambda *a: calls.append("v41dk23")), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(six_rows, "_scores", (torch.zeros(6, 16, 640), torch.zeros(6, dtype=torch.int32)))
    return calls


def attention(monkeypatch, slim, **changes):
    monkeypatch.setenv("VLLM_V41_SLIM_ATTEND6", "1" if slim else "0")
    given = dict(
        q=torch.zeros(6, 16, 512, dtype=torch.half), ring=torch.zeros(256, 512, dtype=torch.half), values=torch.zeros(6, 512, dtype=torch.half),
        positions=torch.arange(6), valid=torch.ones(6, dtype=torch.bool), topk=torch.zeros(6, 512, dtype=torch.int32),
        hot=torch.zeros(1024, 288, dtype=torch.uint8), sink=torch.zeros(16), angles=torch.zeros(4096, 64),
    ) | changes  # fmt: skip
    arguments = dict(window_ring=given["ring"], window_values=given["values"], ratio=2, topk=given["topk"], packed=(SimpleNamespace(direct_decode=True, hot={8: given["hot"]}), 8))
    out = six_rows.attend(given["q"], given["positions"], given["valid"], given["sink"], given["angles"], arguments)
    return given, out


def test_every_buffer_reaches_the_library_in_its_place(monkeypatch, seen):
    given, out = attention(monkeypatch, True)
    ((places, rows, ratio, insert),) = seen
    assert places == [t.data_ptr() for t in (*given.values(), *six_rows._scores, out)]
    assert (rows, ratio, insert) == (1024, 2, True)


def test_off_keeps_the_operator(monkeypatch, seen):
    attention(monkeypatch, False)
    assert seen == ["v41dk23"]


@pytest.mark.parametrize("changes", [{"topk": torch.zeros(6, 511, dtype=torch.int32)}, {"hot": torch.zeros(1000, 288, dtype=torch.uint8)}, {"angles": torch.zeros(5, 64)}])
def test_a_wrong_buffer_stops(monkeypatch, seen, changes):
    with pytest.raises(ValueError, match="v41slima"):
        attention(monkeypatch, True, **changes)
    assert not seen


def test_an_error_of_the_launch_stops(monkeypatch, seen):
    monkeypatch.setattr(slima, "_library", lambda: SimpleNamespace(slim_attend6=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        attention(monkeypatch, True)


def test_it_needs_attend6(monkeypatch):
    monkeypatch.setenv("VLLM_V41_SLIM_ATTEND6", "1")
    monkeypatch.setenv("VLLM_V41_ATTEND6", "0")
    assert envs.VLLM_V41_SLIM_ATTEND6
    with pytest.raises(ValueError, match="VLLM_V41_SLIM_ATTEND6 needs VLLM_V41_ATTEND6"):
        six_rows.prepare(torch.device("cuda", 0))


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41slima.so").write_bytes(b"not what was built")
    (tmp_path / "v41slima.sha256").write_text("0" * 64)
    monkeypatch.setattr(slima, "__file__", str(tmp_path / "v41slima_bind.py"))
    slima._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        slima._library()
