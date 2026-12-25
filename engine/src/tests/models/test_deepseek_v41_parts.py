# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_READ_SLICES: the layer loop with stops gives every sublayer the same words as without, and names its pieces rightly.

On the four-card stand-in of test_deepseek_v41_skip_split.py (its layers write down what they are fed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import test_deepseek_v41_skip_split as bed  # noqa: E402

from vllm.models.deepseek_v41 import model  # noqa: E402
from vllm.models.deepseek_v41.parts import Progress, count_pieces  # noqa: E402


@pytest.mark.parametrize("rows", [877, 4092])
@pytest.mark.parametrize("halves", [False, True])
def test_stops_change_nothing(monkeypatch, rows, halves):
    whole = bed.run(monkeypatch, rows, True)
    stops: list[list[Progress]] = []

    def in_parts(self, hidden, positions, pre, metadata, valid, auxiliary):
        seen: list[Progress] = []
        stops.append(seen)
        parts = self._fused_parts(hidden, positions, pre, metadata, valid, auxiliary, halves)
        while True:
            try:
                seen.append(next(parts))
            except StopIteration as end:
                return end.value

    monkeypatch.setattr(bed.OWNER, "_forward_fused", in_parts)
    cut = bed.run(monkeypatch, rows, True)
    for a, b in zip(whole, cut, strict=True):
        assert [(i, kind) for i, kind, _ in a[0]] == [(i, kind) for i, kind, _ in b[0]]
        assert all(torch.equal(x, y) for (_, _, x), (_, _, y) in zip(a[0], b[0]))
        assert a[1].keys() == b[1].keys()
        assert all(torch.equal(a[1][k].nan_to_num(7.0), b[1][k].nan_to_num(7.0)) for k in a[1])
        assert a[2] == b[2]
    # Layers FIRST to STOP run, the last of them without its experts.
    layers = bed.STOP - bed.FIRST + 1
    pieces = 2 * layers - 1 if halves else layers
    assert len(stops) == 4
    assert all(seen == [Progress(i, pieces) for i in range(pieces)] for seen in stops)


@pytest.mark.parametrize(
    ("start", "end", "skip", "layers", "halves"),
    [(0, 14, None, 14, 28), (0, 14, 20, 14, 28), (14, 28, 20, 7, 13), (28, 40, 20, 1, 1), (28, 40, None, 12, 24), (14, 28, 27, 14, 27)],
)
def test_pieces(start, end, skip, layers, halves):
    assert count_pieces(start, end, skip, False) == layers
    assert count_pieces(start, end, skip, True) == halves


def test_a_forward_without_stops_never_yields(monkeypatch):
    monkeypatch.setattr(model, "Progress", None)  # calling it would raise
    bed.run(monkeypatch, 877, True)
