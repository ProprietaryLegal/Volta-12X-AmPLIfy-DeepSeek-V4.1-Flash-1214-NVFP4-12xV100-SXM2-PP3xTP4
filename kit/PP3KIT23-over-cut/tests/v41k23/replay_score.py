#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check 1214 per-rank prefill head sums on captured long-context queries.

Use the serving interpreter, one V100, INDEX_TOPK=1, INDEX_FUSE=ilp4,
the original INDEX_FUSE_LIB and SCORE_PREFILL=1, SCORE_PAIRS=1.
With --coverage, extend
real spans to test addressing. No timing data is derived from those spans.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import attention_ops as ops


def exact(reference: torch.Tensor, got: torch.Tensor) -> None:
    assert got.shape == reference.shape and got.dtype == reference.dtype == torch.float16
    assert reference.isfinite().all()
    assert torch.equal(reference.view(torch.int16), got.view(torch.int16))


def verify(
    q: torch.Tensor, weights: torch.Tensor, keys: torch.Tensor, live: int,
    recorded: torch.Tensor | None, *, admitted: bool = True,
) -> None:
    shape = (len(q), len(keys))
    native = ops._INDEX_FUSE.scorer
    old = q.new_full(shape, float("nan"))
    native(old, q, weights, keys, live)
    if recorded is not None:
        exact(recorded, old)
    got = torch.empty_like(old)

    def check() -> None:
        exact(old, got)
        assert got[:, live:].view(torch.int16).eq(0).all()

    try:
        for legacy in (False, True):
            for pairs in (False, True):
                ops._SCORE_PREFILL, ops._SCORE_PAIRS = legacy, pairs
                got.fill_(float("nan"))
                ops._score_prefill(got, q, weights, keys, live)
                check()
        for direct, accepted in (
            (torch.ops.v41k23.score_prefill, admitted),
            (torch.ops.v41k23.score_pairs, admitted and len(keys) >= 65536 and len(keys) % 2 == 0),
        ):
            got.fill_(float("nan"))
            if not accepted:
                try:
                    direct(got, q, weights, keys, live)
                except RuntimeError as exc:
                    assert "K23 prefill scorer requires" in str(exc)
                else:
                    raise AssertionError(f"accepted {shape}")
                assert got.isnan().all()
                continue
            direct(got, q, weights, keys, live)
            check()
        if admitted:
            for pairs in (False, True):
                ops._SCORE_PAIRS = pairs
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    ops._score_prefill(got, q, weights, keys, live)
                got.fill_(float("nan"))
                graph.replay()
                check()
                del graph
    finally:
        ops._SCORE_PREFILL = ops._SCORE_PAIRS = True


def replay(root: Path, layer: int, coverage: bool) -> None:
    data = torch.load(root / f"index-{layer}.pt", map_location="cpu", weights_only=True)
    q, w, keys, partial = (data[k] for k in ("q", "weights", "keys", "partial"))
    live = int(data["live"])
    assert len(q) == min(int(data["block"]), 256)
    assert len(keys) == int(data["width"]) and 0 < live <= len(keys)
    assert q.shape == (len(w), 8, 128) and w.shape == (len(q), 8)
    assert keys.shape[1:] == (128,) and partial.shape == (len(q), len(keys))
    verify(q.cuda(), w.cuda(), keys.cuda(), live, partial.cuda())
    print("EXACT recorded", layer, tuple(partial.shape), flush=True)
    if coverage:
        cases = [(64, 32768, 0), (64, 32768, 32768), (128, 262144, 262144), (1024, 32768, 32768)]
        cases.extend([(64, 65536, n) for n in (0, 1, 1023, 1024, 1025, 65535, 65536)])
        cases.extend([(512, 65536, 65536), (72, 65538, 65537)])
        cases.extend((72, 65536 + i, 65536 - i) for i in range(32))
        rejects = [(63, 32768, 32768), (65, 32768, 32768), (64, 32767, 32767),
                   (136, 262144, 262144), (64, 262145, 262145), (1032, 32768, 32768)]
        for rows, width, count in cases + rejects:
            r = torch.arange(rows) % len(q)
            k = torch.arange(width) % live
            verify(q[r].cuda(), w[r].cuda(), keys[k].cuda(), count, None,
                   admitted=(rows, width, count) not in rejects)
        print("EXACT capacity", layer, len(cases), len(rejects), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--layers", type=int, nargs="+", default=(2, 20))
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    assert ops._SCORE_PREFILL and ops._SCORE_PAIRS and ops._INDEX_FUSE.name == "ilp4"
    torch.set_num_threads(1)
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in args.layers:
            replay(args.root, layer, args.coverage)


if __name__ == "__main__":
    main()
