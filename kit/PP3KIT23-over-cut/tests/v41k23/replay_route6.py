#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check fast routing on real 1214 logits, repeated columns, and CUDA graphs."""

import argparse
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.model_executor.kernels.mhc import deepseek_v41 as mhc
from vllm.model_executor.kernels.mhc import deepseek_v41_router as router


def check(
    probs: torch.Tensor, ids: torch.Tensor, actual: tuple[torch.Tensor, torch.Tensor]
) -> None:
    p, i = actual
    assert p.dtype == probs.dtype == torch.float32 and i.dtype == torch.int32
    assert probs.isfinite().all() and torch.equal(
        probs.view(torch.int32), p.view(torch.int32)
    )
    assert torch.equal(ids, i)


def replay(source: Path, layers: list[int]) -> None:
    assert mhc._GATE6 and router._FAST and router._FAST_WARPS == 4 and router._ROUTE6
    cases = []
    for index in layers:
        d = torch.load(
            source / f"dec-{index}.pt", weights_only=True, map_location="cpu"
        )
        logits = mhc.fp32_projection(d["x"].cuda(), d["w"].cuda())
        assert logits.shape == (6, 384)
        cases.append((logits, d["bias"].cuda(), d["p"].cuda(), d["ids"].cuda()))
    for z, bias, _, _ in cases[:2]:
        repeated = z[:, :48].repeat(1, 8)
        b = bias[:48].repeat(8)
        p, ids = router.route_topk(repeated, b, fast=False)
        cases.append((repeated, b, p, ids))
    for z, bias, p, ids in cases:
        check(p, ids, router.route_topk(z, bias))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        results = [router.route_topk(z, b) for z, b, _, _ in cases]
    for p, i in results:
        p.fill_(float("nan"))
        i.fill_(-1)
    g.replay()
    for (_, _, p, ids), result in zip(cases, results, strict=True):
        check(p, ids, result)
    print("EXACT six-row routes, eager and graph", len(cases), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument(
        "--layers", type=int, nargs="+", default=list(range(40)), choices=range(40)
    )
    args = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        raise RuntimeError("requires assertions and one visible V100")
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(args.captures, args.layers)
