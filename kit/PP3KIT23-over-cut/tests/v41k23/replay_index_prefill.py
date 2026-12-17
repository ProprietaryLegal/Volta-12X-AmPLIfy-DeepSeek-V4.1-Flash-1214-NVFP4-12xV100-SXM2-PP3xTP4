#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check packed prefill selection on real 1214 reduced FP16 score rows.

Use --capacity on the recorded six-row long-context scores to check
addressing and split ties across adjacent copies of their live columns.
There are no performance measurements on these constructed layouts.
Without --capacity, use the recorded prefill scores. Enable INDEX_PREFILL
INDEX_SPARSE and INDEX_WARP, including for the layout checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import index_topk as ix


def reference(raw: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor, ratio: int) -> torch.Tensor:
    scores = raw.view(torch.int16).int() & 65535
    key = torch.where(scores >= 32768, 65535 - scores, scores | 32768)
    result = torch.full((len(raw), 512), -1, dtype=torch.int32)
    for i, count in enumerate((((pos + 1) // ratio).clamp(max=raw.shape[1]) * valid).tolist()):
        assert raw[i, :count].isfinite().all()
        chosen = torch.argsort(key[i, :count], descending=True, stable=True)[:512]
        result[i, :len(chosen)] = chosen.sort().values
    return result


def verify(scores: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor, ratio: int,
           gold: torch.Tensor, admitted: bool = True) -> None:
    assert (pos.dtype, valid.dtype, scores.dtype) == (torch.int64, torch.bool, torch.float16)
    assert len(scores) == len(valid) == len(pos) == len(gold)
    out = torch.empty_like(gold)

    def check() -> None:
        assert torch.equal(gold, out), (scores.shape, int((gold != out).sum()))

    try:
        for legacy in (False, True):
            for sparse in (False, True):
                ix._INDEX_PREFILL, ix._INDEX_SPARSE = legacy, sparse
                for warp in (False, True):
                    ix._INDEX_WARP = warp
                    out.fill_(-7)
                    ix.index_topk(out, scores, pos, valid, ratio)
                    check()
        for direct in (torch.ops.v41k23.index_prefill, torch.ops.v41k23.index_sparse,
                       torch.ops.v41k23.index_warp):
            out.fill_(-7)
            if not admitted:
                try:
                    direct(scores, pos, valid, out, ratio)
                except RuntimeError as exc:
                    assert "64..1024 rows" in str(exc)
                else:
                    raise AssertionError(f"accepted {scores.shape}")
                assert out.eq(-7).all()
                continue
            direct(scores, pos, valid, out, ratio)
            check()
        if admitted:
            for sparse, warp in ((False, False), (True, False), (True, True)):
                ix._INDEX_SPARSE, ix._INDEX_WARP = sparse, warp
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    ix.index_topk(out, scores, pos, valid, ratio)
                out.fill_(-7)
                graph.replay()
                check()
                del graph
    finally:
        ix._INDEX_PREFILL = ix._INDEX_SPARSE = ix._INDEX_WARP = True


def snapshot(root: Path, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    d = torch.load(root / f"index-{layer}.pt", weights_only=True, map_location="cpu")
    raw, pos, valid, ratio = d["scores"], d["pos"], d["valid"], int(d["ratio"])
    assert ratio in (1, 2) and raw.ndim == 2
    assert torch.equal(reference(raw, pos, valid, ratio), d["idx"].int())
    return raw, pos, valid, ratio


def capacity(root: Path, layer: int) -> None:
    raw, positions, _, ratio = snapshot(root, layer)
    # For every row use the same valid-length prefix. Repeat the actual
    # span without changing a score. Physical extent determines the last
    # reachable position under floor((position + 1) / ratio).
    common = int(((positions + 1) // ratio).min())
    assert common <= raw.size(1)
    full = raw[:, :common].repeat(1, (262145 + common - 1) // common)
    cases = [(64 + i, 32768 + i) for i in range(32)]
    for step in (2048, 16384):
        for edge in range(32768 + step, 262145, step):
            cases.extend((64, n) for n in (edge - 1, edge, edge + 1) if n <= 262144)
    cases.extend(((128, 262144), (1024, 32768)))
    rejects = [(63, 32768), (64, 32767), (129, 262144), (64, 262145), (1025, 32768)]
    for m, width in cases + rejects:
        source = full[:, :width]
        lengths = torch.full((len(raw),), width, dtype=torch.int64)
        pos = lengths * ratio - 1
        valid = lengths > 0
        expected = reference(source, pos, valid, ratio)
        indices = torch.arange(m) % len(raw)
        verify(source[indices].cuda(), pos[indices].cuda(), valid[indices].cuda(),
               ratio, expected[indices].cuda(), (m, width) not in rejects)
    print("EXACT capacity", layer, len(cases), len(rejects), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity", action="store_true")
    parser.add_argument("--layers", type=int, nargs="+", default=(2, 20))
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    assert ix._INDEX_PREFILL and ix._INDEX_SPARSE and ix._INDEX_WARP
    torch.set_num_threads(1)
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in args.layers:
            if args.capacity:
                capacity(args.root, layer)
            else:
                raw, pos, valid, ratio = snapshot(args.root, layer)
                expected = reference(raw, pos, valid, ratio)
                verify(raw.cuda(), pos.cuda(), valid.cuda(), ratio, expected.cuda())
                print("EXACT prefill", layer, tuple(raw.shape), flush=True)


if __name__ == "__main__":
    main()
