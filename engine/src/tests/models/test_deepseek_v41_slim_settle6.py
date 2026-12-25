# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_SLIM_SETTLE6: which launch each half of a layer takes, and what reaches its library. No card."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.model_executor.kernels import v41slims_bind as slims
from vllm.models.deepseek_v41 import six_rows

F16, PEERS = torch.half, (4096, 8192, 12288, 16384)


@pytest.fixture
def seen(monkeypatch):
    """The library's own entry, v41dk23's operator, and a card that says it is sm_70."""
    calls = []

    def entry(rank, box, places, stream):
        calls.append((rank, [box[i] for i in range(4)], [places[i] for i in range(17)]))
        return 0

    monkeypatch.setattr(slims, "_library", lambda: SimpleNamespace(slim_settle6=entry))
    monkeypatch.setattr(torch.ops, "v41dk23", SimpleNamespace(settle6=lambda *a: calls.append("v41dk23")), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(six_rows, "_work", (torch.zeros(6, 20, 26), torch.zeros(3, dtype=torch.int32)))
    return calls


def half(monkeypatch, slim, experts, **changes):
    monkeypatch.setenv("VLLM_V41_SLIM_SETTLE6", "1" if slim else "0")
    x, routed, weights = torch.zeros(6, 5120, dtype=F16), torch.zeros(36, 5120, dtype=F16), torch.zeros(6, 6)
    given = dict(
        residual=torch.zeros(6, 4, 5120), post=torch.zeros(6, 4), comb=torch.zeros(6, 4, 4), collapse=torch.zeros(6, 4),
        norm=torch.zeros(5120), fn=torch.zeros(24, 20480), scale=torch.zeros(3), base=torch.zeros(24),
    ) | changes  # fmt: skip
    push = SimpleNamespace(peers=PEERS, rank=2, device=torch.device("cpu"), transition=lambda *a: "served")
    projection = given.pop("projection", six_rows.RoutedRows(routed, weights, x) if experts else x)
    got = six_rows.settle(push, given["residual"], projection, *(given[n] for n in ("post", "comb", "collapse", "norm", "fn", "scale", "base")))
    return (x, routed, weights), given, got


@pytest.mark.parametrize("experts", [True, False])
def test_every_buffer_reaches_the_library_in_its_place(monkeypatch, seen, experts):
    (x, routed, weights), given, (out, (pre, post_next, comb_next)) = half(monkeypatch, True, experts)
    ((rank, box, places),) = seen
    routes = [routed.data_ptr(), weights.data_ptr()] if experts else [None, None]
    rest = [given[n] for n in ("residual", "post", "comb", "fn", "collapse", "norm", "scale", "base")]
    assert (rank, box) == (2, list(PEERS))
    assert places == [x.data_ptr(), *routes, *(t.data_ptr() for t in (*rest, out, pre, post_next, comb_next, *six_rows._work))]


def test_off_keeps_both_launches(monkeypatch, seen):
    assert half(monkeypatch, False, False)[2] == "served" and seen == []
    half(monkeypatch, False, True)
    assert seen == ["v41dk23"]


@pytest.mark.parametrize("changes", [{"fn": torch.zeros(24, 5120)}, {"comb": torch.zeros(6, 16)}, {"residual": torch.zeros(6, 5120, 4).transpose(1, 2)}])
def test_a_wrong_buffer_stops(monkeypatch, seen, changes):
    with pytest.raises(ValueError, match="v41slims"):
        half(monkeypatch, True, True, **changes)
    assert not seen


def test_a_pair_after_the_attention_stops(monkeypatch, seen):
    pair = torch.zeros(6, 5120, dtype=F16), torch.zeros(6, 5120, dtype=F16)
    with pytest.raises(ValueError, match="not a pair"):
        half(monkeypatch, True, False, projection=pair)


def test_an_error_of_the_launch_stops(monkeypatch, seen):
    monkeypatch.setattr(slims, "_library", lambda: SimpleNamespace(slim_settle6=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        half(monkeypatch, True, True)


def test_outside_a_capture_it_stops(monkeypatch, seen):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(RuntimeError, match="graphs"):
        half(monkeypatch, True, False)


def test_it_needs_settle6(monkeypatch):
    monkeypatch.setenv("VLLM_V41_SLIM_SETTLE6", "1")
    monkeypatch.setenv("VLLM_V41_SETTLE6", "0")
    assert envs.VLLM_V41_SLIM_SETTLE6
    with pytest.raises(ValueError, match="VLLM_V41_SLIM_SETTLE6 needs VLLM_V41_SETTLE6"):
        six_rows.prepare(torch.device("cuda", 0))


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41slims.so").write_bytes(b"not what was built")
    (tmp_path / "v41slims.sha256").write_text("0" * 64)
    monkeypatch.setattr(slims, "__file__", str(tmp_path / "v41slims_bind.py"))
    slims._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        slims._library()
