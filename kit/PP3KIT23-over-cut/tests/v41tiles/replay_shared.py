#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run captured inputs through six-row 1214 shared projections and its prior operator."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from vllm.models.deepseek_v41 import dense_tm


def load(
    source: Path, index: int, role: str
) -> tuple[dense_tm.SmallM, torch.Tensor, list[torch.Tensor]]:
    records = (
        torch.load(p, weights_only=True, map_location="cpu")
        for p in sorted(source.glob(f"dense-{index}-*.pt"))
    )
    (d,) = (record for record in records if record["role"] == role)
    assert (d["warps"], d["split"], d["acc"]) == (8, 2, 1)
    parts = [
        ([d[key][i].cuda() for key in ("codes", "high", "scale")], d["fmt"], width)
        for i, width in enumerate(d["widths"])
    ]
    runner = dense_tm.SmallM(parts, d["k"], role=role, x_offsets=d["x_offsets"])
    assert runner.use_x and runner.shared6
    return runner, d["x"].cuda().contiguous(), [v.cuda() for v in d["views"]]


def check(expected: list[torch.Tensor], got: list[torch.Tensor]) -> None:
    for ref, y in zip(expected, got, strict=True):
        assert y.dtype == ref.dtype == torch.half and ref.isfinite().all()
        assert torch.equal(ref.view(torch.int16), y.view(torch.int16))


def verify(source: Path, index: int, role: str) -> None:
    runner, x, expected = load(source, index, role)
    assert x.size(0) == 6
    runner.shared6 = False
    check(expected, runner(x))
    runner.shared6 = True
    check(expected, runner(x))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        got = runner(x)
    for _ in range(4):
        for t in got:
            t.fill_(float("nan"))
        runner.workspace.fill_(float("nan"))
        g.replay()
        check(expected, got)
        assert not runner.counters.any().item()
    # Alternating back to dmv13 must still see every ticket reset.
    runner.shared6 = False
    check(expected, runner(x))
    assert not runner.counters.any().item()
    print("EXACT six-row eager and graph", role, index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 5, 15, 29])
    args = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        raise RuntimeError("requires assertions and one visible V100")
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in args.layers:
            for role in ("shared",):
                verify(args.captures, layer, role)
