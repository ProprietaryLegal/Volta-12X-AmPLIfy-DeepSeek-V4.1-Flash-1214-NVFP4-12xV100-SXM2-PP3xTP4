# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_SLIM_ROUTE6: which launches a six-row round's router takes, and what reaches their library. No card."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41slimr_bind as slimr
from vllm.model_executor.kernels.mhc import deepseek_v41 as projections
from vllm.model_executor.kernels.mhc import deepseek_v41_router as router

F32, I32 = torch.float32, torch.int32


class OnCard(torch.Tensor):
    """A CPU tensor that says it lies on a card."""

    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return torch.device("cuda", 0)


@pytest.fixture
def seen(monkeypatch):
    calls = []
    lib = SimpleNamespace(slim_gate6=lambda *a: calls.append(("gate", a[:3])) or 0, slim_pick6=lambda *a: calls.append(("pick", a[:7])) or 0)
    monkeypatch.setattr(slimr, "_library", lambda: lib)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, device=None, **k: empty(*a, **k).as_subclass(OnCard))
    for name in ("_live_pick6", "_astra_pick6", "_route_fast", "_route"):
        monkeypatch.setattr(router, name, {(6,): lambda *a, name=name, **k: calls.append(name), (5,): lambda *a, name=name, **k: calls.append(name)})
    monkeypatch.setattr(router, "_ROUTE6", True)
    monkeypatch.setattr(router, "_FAST", True)
    monkeypatch.setattr(router, "_FAST_WARPS", 4)
    monkeypatch.setattr(projections, "_GATE6", True)
    monkeypatch.setattr(projections, "_COL_PROJECTION", False)
    monkeypatch.setattr("vllm.model_executor.kernels.v41retry_bind.gate6", lambda *a: calls.append("retry"))
    monkeypatch.setenv("VLLM_V41_RETRY_GATE6", "1")
    return calls


def card(*shape, dtype=F32):
    return torch.zeros(*shape, dtype=dtype).as_subclass(OnCard)


def test_the_scores_reach_the_library(monkeypatch, seen):
    monkeypatch.setenv("VLLM_V41_SLIM_ROUTE6", "1")
    x, weight = card(6, 5120, dtype=torch.half), card(384, 5120, dtype=torch.bfloat16)
    out = projections.fp32_projection(x, weight)
    assert seen == [("gate", (x.data_ptr(), weight.data_ptr(), out.data_ptr()))]


@pytest.mark.parametrize("live", [True, False])
def test_the_choice_reaches_the_library(monkeypatch, seen, live):
    monkeypatch.setenv("VLLM_V41_SLIM_ROUTE6", "1")
    logits, bias = card(6, 384), card(384)
    rows = SimpleNamespace(input_ids=card(6, dtype=I32), drafts=card(1, dtype=I32), dead=129279) if live else None
    probs, ids = router.route_topk(logits, bias, live=rows)
    way = (rows.input_ids.data_ptr(), rows.drafts.data_ptr(), 129279) if live else (None, None, 0)
    assert seen == [("pick", (logits.data_ptr(), bias.data_ptr(), *way, probs.data_ptr(), ids.data_ptr()))]


def test_off_keeps_the_served_launches(monkeypatch, seen):
    monkeypatch.setenv("VLLM_V41_SLIM_ROUTE6", "0")
    projections.fp32_projection(card(6, 5120, dtype=torch.half), card(384, 5120, dtype=torch.bfloat16))
    router.route_topk(card(6, 384), card(384))
    assert seen == ["retry", "_astra_pick6"]


def test_five_rows_keep_their_launch(monkeypatch, seen):
    monkeypatch.setenv("VLLM_V41_SLIM_ROUTE6", "1")
    router.route_topk(card(5, 384), card(384))
    assert seen == ["_route_fast"]


def test_a_wrong_buffer_stops(seen):
    with pytest.raises(ValueError, match="v41slimr"):
        slimr.gate6(card(6, 5120), card(384, 5120, dtype=torch.bfloat16), card(6, 384))
    with pytest.raises(ValueError, match="v41slimr"):
        slimr.pick6(card(6, 384), card(383), None, card(6, 6), card(6, 6, dtype=I32))
    with pytest.raises(ValueError, match="v41slimr"):
        slimr.pick6(card(6, 384), card(384), (card(6, dtype=torch.int64), card(1, dtype=I32), 1), card(6, 6), card(6, 6, dtype=I32))
    assert not seen


def test_an_error_of_a_launch_stops(monkeypatch, seen):
    monkeypatch.setattr(slimr, "_library", lambda: SimpleNamespace(slim_gate6=lambda *a: 700))
    with pytest.raises(RuntimeError, match="gate6 CUDA error 700"):
        slimr.gate6(card(6, 5120, dtype=torch.half), card(384, 5120, dtype=torch.bfloat16), card(6, 384))


@pytest.mark.parametrize("name, value", [("VLLM_V41_GATE6", "0"), ("VLLM_V41_ROUTE6", "0"), ("VLLM_V41_ROUTE_FAST", "0"), ("VLLM_V41_ROUTE_WARPS", "1")])
def test_it_needs_the_launches_it_stands_for(monkeypatch, name, value):
    monkeypatch.setattr(slimr, "_library", lambda: None)
    for n, v in (("VLLM_V41_GATE6", "1"), ("VLLM_V41_ROUTE6", "1"), ("VLLM_V41_ROUTE_FAST", "1"), ("VLLM_V41_ROUTE_WARPS", "4")):
        monkeypatch.setenv(n, v)
    slimr.prepare()
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"needs {name}"):
        slimr.prepare()


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41slimr.so").write_bytes(b"not what was built")
    (tmp_path / "v41slimr.sha256").write_text("0" * 64)
    monkeypatch.setattr(slimr, "__file__", str(tmp_path / "v41slimr_bind.py"))
    slimr._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        slimr._library()
