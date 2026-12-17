#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay both actual Q5_K groups against captured six-row outputs on a V100."""

import argparse
from pathlib import Path

import torch
from vllm.models.deepseek_v41 import dense_tm


def load(
    source: Path, index: int
) -> tuple[dense_tm.SmallM, torch.Tensor, torch.Tensor]:
    records = (
        torch.load(p, weights_only=True, map_location="cpu")
        for p in sorted(source.glob(f"dense-{index}-*.pt"))
    )
    (d,) = (record for record in records if record["role"] == "wo_a")
    assert (d["fmt"], d["k"], d["warps"], d["split"], d["acc"]) == (1, 4096, 8, 2, 1)
    parts = [
        ([d[key][i].cuda() for key in ("codes", "high", "scale")], d["fmt"], width)
        for i, width in enumerate(d["widths"])
    ]
    runner = dense_tm.SmallM(
        parts, d["k"], role="wo_a", config_widths=[1024], x_offsets=d["x_offsets"]
    )
    assert runner.woa6 and runner.use_x
    x = d["x"].cuda().contiguous()
    return runner, x, torch.cat(d["views"], -1).cuda()


def verify(source: Path, index: int) -> None:
    runner, x, expected = load(source, index)
    assert x.shape == (6, 8192) and expected.shape == (6, 2048)
    assert expected.isfinite().all()
    y = torch.empty_like(expected)
    runner(x, list(y.split(1024, dim=1)))
    assert torch.equal(expected.view(torch.int16), y.view(torch.int16))

    def project() -> None:
        torch.ops.v41tiles.woa6(x, runner.codes, runner.high, runner.scale, y)

    y.fill_(float("nan"))
    project()
    assert torch.equal(expected.view(torch.int16), y.view(torch.int16))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        project()
    y.fill_(float("nan"))
    g.replay()
    assert torch.equal(expected.view(torch.int16), y.view(torch.int16))
    print("EXACT wo_a eager and graph", index, flush=True)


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
            verify(args.captures, layer)
