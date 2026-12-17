#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the six-token index scorer against both original CUDA scorers.

Use one V100 with INDEX_TC, INDEX_TILED and SCORE6 enabled. The captures
are live 1214 rank inputs. Only the boundary checks repeat keys to capacity.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.model_executor.layers.quantization.gguf_v41_moe import _expert_major_ready
from vllm.models.deepseek_v41 import index_tiled as tiled


def same(x: torch.Tensor, y: torch.Tensor) -> None:
    assert x.shape == y.shape and x.dtype == y.dtype == torch.float16
    assert x.isfinite().all() and torch.equal(x.view(torch.int16), y.view(torch.int16))


def replay(root: Path, layer: int) -> None:
    data = torch.load(root / f"decode-{layer}.pt", map_location="cpu", weights_only=True)
    ratio = int(data["ratio"])
    cap, width = int(data["capacity"]), int(data["width"])
    q, w, pos = (data[key].cuda() for key in ("q", "w", "pos"))
    actual = pos.clone()
    live = (int(pos[-1]) + 1) // ratio
    assert q.shape == (48, 128) and w.shape == (48,) and pos.shape == (6,)
    assert ratio in (1, 2) and 0 < live <= cap <= width <= 524296
    assert data["keys"].shape == (live, 68)
    keys = data["keys"].repeat((cap + live - 1) // live, 1)[:cap].contiguous().cuda()
    old = q.new_empty((6, width))
    slow = torch.empty_like(old)
    got = torch.empty_like(old)
    expected = torch.zeros(4, dtype=torch.int64, device=q.device)
    counters = torch.zeros_like(expected)
    tiled._TC_STATE["counters"] = counters

    def check(n: int, *, force: bool = False) -> None:
        if n == live:
            pos.copy_(actual)
        elif n:
            pos.copy_((torch.arange(6, device=q.device) + n * ratio - 6).clamp_min(0))
        else:
            pos.fill_(-1)
        for dest in (old, slow):
            dest.fill_(-7)
            dest[:, :n].fill_(float("nan"))
        expected.zero_()
        torch.ops.v41k.index_scores_decode(slow, q, w, keys, pos, 8, ratio)
        torch.ops.v41idx3.index_scores_tc(old, q, w, keys, pos, 8, ratio, 0, expected)
        same(old, slow)
        assert (old[:, n:] == -7).all()
        assert expected[2:].tolist() == [int(n > 0), n * 6]
        if n == live:
            same(old[:, :n].contiguous(), data["partial"].cuda())
        if force:
            assert expected[0] > 0 and expected[1] > 0

        def reset() -> None:
            counters.zero_()
            got.fill_(-7)
            got[:, :n].fill_(float("nan"))

        def judge() -> None:
            same(old, got)
            assert torch.equal(expected, counters)

        for enabled in (False, True):
            tiled._SCORE6 = enabled
            reset()
            tiled.scores(got, q, w, keys, pos, 8, ratio)
            judge()
        reset()
        torch.ops.v41k23.score6(got, q, w, keys, pos, ratio, counters)
        judge()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            tiled.scores(got, q, w, keys, pos, 8, ratio)
        reset()
        graph.replay()
        judge()
        print("EXACT", layer, n, expected.tolist(), flush=True)

    try:
        for n in (0, 1, 31, 32, 33, 63, 64, 65, 10239, 10240, 10241, live, cap):
            check(n)
        # Force the fine guard using the low mantissa bit of the real queries.
        q.view(torch.int16).bitwise_or_((q != 0).to(torch.int16))
        check(65, force=True)
    finally:
        tiled._SCORE6 = True
        tiled._TC_STATE["counters"] = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    assert tiled._SCORE6 and tiled._TC and tiled._KNOB == "1" and _expert_major_ready()
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in (2, 20):
            replay(args.root, layer)


if __name__ == "__main__":
    main()
