#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check decode attention against 1214 captures and the original K2 chain."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import attention_ops as ops


def exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.isfinite().all()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def verify(root: Path, layer: int, n: int) -> None:
    d = torch.load(root / f"dec-{layer}.pt", map_location="cpu", weights_only=True)
    q, keys, unused, answer = (d[k][:n].cuda() for k in ("q", "keys", "unused", "expected"))
    sink = d["sink"].cuda()
    assert keys.shape == (n, 640, 512)
    scores = q.new_empty((n, 16, 640), dtype=torch.float32)
    out = torch.empty_like(q)

    def run() -> None:
        ops._attend_fused(q, keys, unused, 512**-0.5, sink, out, scores)

    try:
        ops._QK6 = ops._PV_DECODE = False
        run()
        exact(out, answer)
        original = scores.clone()
    finally:
        ops._QK6 = ops._PV_DECODE = True
    def check_graph() -> None:
        for replay in (False, True):
            scores.fill_(float("nan"))
            out.fill_(float("nan"))
            if replay:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    run()
                graph.replay()
            else:
                run()
            exact(scores, original)
            exact(out, answer)

    try:
        for ops._QK6, ops._PV_DECODE in ((True, False), (False, True), (True, True)):
            check_graph()
    finally:
        ops._QK6 = ops._PV_DECODE = True
    print("EXACT chain", layer, n, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    assert ops._ATTN_CHAIN and ops._ATTN_FUSED and ops._QK6 and ops._PV_DECODE
    v41k23.load()
    assert torch.ops.v41k23.qk6 and torch.ops.v41k23.pv_decode
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in (5, 15, 29):
            for n in range(2, 7):
                verify(args.captures, layer, n)


if __name__ == "__main__":
    main()
