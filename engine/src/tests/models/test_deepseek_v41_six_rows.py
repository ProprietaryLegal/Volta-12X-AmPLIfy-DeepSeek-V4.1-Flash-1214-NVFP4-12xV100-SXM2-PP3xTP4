# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which attention calls VLLM_V41_ATTEND6 takes, and what it hands to the operator. No card."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41 import six_rows

HOT = torch.zeros(1024, 288, dtype=torch.uint8)


def layer(**changes):
    """The arguments V41Attention.forward builds for a layer with a ring and chosen keys."""
    arguments = dict(
        window_block=16,
        window_ring=torch.zeros(256, 512, dtype=torch.half),
        window_values=torch.zeros(6, 512, dtype=torch.half),
        ratio=2,
        topk=torch.zeros(6, 512, dtype=torch.int32),
        packed=(SimpleNamespace(direct_decode=True, hot={8: HOT}), 8),
    )
    return {k: v for k, v in (arguments | changes).items() if v is not None}


def call(arguments, rows=6, angles=True):
    return six_rows.attend(
        torch.zeros(rows, 16, 512, dtype=torch.half), torch.arange(rows), torch.ones(rows, dtype=torch.bool),
        torch.zeros(16), torch.zeros(4096, 64) if angles else None, arguments,
    )


@pytest.fixture
def seen(monkeypatch):
    calls = []
    monkeypatch.setattr(six_rows, "_scores", ("scores", "arrived"))
    monkeypatch.setattr(torch.ops, "v41dk23", SimpleNamespace(attend6=lambda *a: calls.append(a)), raising=False)
    return calls


def test_a_ring_layer_with_chosen_keys_goes_to_the_operator(seen):
    arguments = layer()
    out = call(arguments)
    (args,) = seen
    assert out.shape == (6, 16, 512) and out.dtype == torch.half
    assert args[1] is arguments["window_ring"] and args[2] is arguments["window_values"]
    assert args[5] is arguments["topk"] and args[6] is HOT
    assert args[9:13] == (2, True, "scores", "arrived") and args[13] is out


@pytest.mark.parametrize("arguments, rows", [(layer(), 5), (layer(), 1), (layer(window_ring=None), 6), (layer(packed=None), 6)])
def test_other_calls_keep_their_launches(seen, arguments, rows):
    assert call(arguments, rows) is None and not seen


def test_a_missing_part_is_an_error_not_a_detour(seen, monkeypatch):
    away = SimpleNamespace(direct_decode=False, hot={8: HOT})
    for arguments, angles in ((layer(), False), (layer(packed=(away, 8)), True)):
        with pytest.raises(RuntimeError, match="ATTEND6"):
            call(arguments, angles=angles)
    monkeypatch.setattr(six_rows, "_scores", None)
    with pytest.raises(RuntimeError, match="ATTEND6"):
        call(layer())
    assert not seen
