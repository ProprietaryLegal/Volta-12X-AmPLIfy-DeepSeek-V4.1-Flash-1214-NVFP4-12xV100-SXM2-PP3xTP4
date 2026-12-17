#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay packed mode 3 attention and its last 60 queries on 1214 snapshots.

Run with ATTN_{FUSED,PACKED_PREFILL,HOT_TAIL,PREFILL_IDS,LAST60,WARP_PASS,BANKS}
enabled. The independent references use the original mode 3 extension and
the two actual torch.bmm operations for the final 60 rows.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import attention_ops as ops
from vllm.models.deepseek_v41 import prefill_fused_attn as pa


@dataclass(frozen=True)
class Snapshot:
    """Resident fields from one captured KV source, at its hot row capacity."""

    sources: dict[int, int]
    hot_rows: dict[int, int]
    hot: dict[int, torch.Tensor]
    max_len: int


def exact(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.isfinite().all() and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def verify(root: Path, layer: int) -> None:
    d = torch.load(root / f"pf-{layer}.pt", map_location="cpu", weights_only=True)
    source = {5: 2, 15: 14, 29: 20}[layer]
    q, pos, valid, ring, values, hot, sink, topk = (
        d[k].cuda() for k in ("q", "pos", "valid", "ring", "values", "hot", "sink", "topk")
    )
    ratio = int(d["ratio"].item())
    assert len(q) >= 1024 and (layer == 29 or len(q) == 4092)
    assert int(pos.max() + 1) // ratio <= len(hot)
    store = Snapshot({source: ratio}, {source: len(hot)}, {source: hot}, len(hot) * ratio)
    rows = torch.cat((ring, values))
    w = pa.window_ids(pos, valid, len(ring), 128)
    c = pa.compressed_ids(pos, valid, topk, ratio, len(hot))
    mask = torch.cat((w, c), 1) < 0
    orig = pa.extension()
    base = torch.ops.v41k23

    def soft(s: torch.Tensor, u: torch.Tensor, p: torch.Tensor) -> None:
        ops._sink_softmax[(len(s) * 16,)](
            s, u, sink, p, 512**-0.5, HEADS=16, WIDTH=640, BLOCK=1024, num_warps=4,
        )

    # Get the reference rows from a full pass ending at the same position.
    gold_s = q.new_empty((1024, 16, 640), dtype=torch.float32)
    gold_p = q.new_empty((1024, 16, 640))
    gold_o = q.new_empty((1024, 16, 512))
    orig.fwd_qk(q[-1024:], rows, w[-1024:], hot, c[-1024:], gold_s)
    soft(gold_s, mask[-1024:], gold_p)
    orig.fwd_pv(gold_p, rows, w[-1024:], hot, c[-1024:], gold_o)

    keys = q.new_empty((60, 640, 512))
    unused = valid.new_empty((60, 640))
    base.gather_hot(ring, values, pos, valid, topk, hot, keys, unused, ratio, len(q) - 60, 640)
    exact(unused, mask[-60:])
    s60 = q.new_empty((60, 16, 640), dtype=torch.float32)
    p60 = q.new_empty((60, 16, 640))
    torch.bmm(q[-60:], keys.transpose(1, 2), out=s60, out_dtype=torch.float32)
    soft(s60, unused, p60)
    exact(s60, gold_s[-60:])
    exact(p60, gold_p[-60:])
    exact(torch.bmm(p60, keys), gold_o[-60:])

    for n, warp in ((960, True), (1020, False), (1020, True), (1024, True)):
        inputs = (rows, w[-n:], hot, c[-n:])
        s, p, o = (torch.full_like(t[-n:], float("nan")) for t in (gold_s, gold_p, gold_o))

        def run() -> None:
            base.fwd_qk_pass(q[-n:], *inputs, s, warp)
            soft(s, mask[-n:], p)
            base.fwd_pv_pass(p, *inputs, o, warp)

        run()
        for got, ref in ((s, gold_s), (p, gold_p), (o, gold_o)):
            exact(got, ref[-n:])
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
            run()
        for tensor in (s, p, o):
            tensor.fill_(float("nan"))
        capture.replay()
        for got, ref in ((s, gold_s), (p, gold_p), (o, gold_o)):
            exact(got, ref[-n:])
        del capture

    for n in (960, 1020, 1024):
        inputs = (rows, w[-n:], hot, c[-n:])
        s, p, o = (torch.full_like(t[-n:], float("nan")) for t in (gold_s, gold_p, gold_o))

        def run_banks() -> None:
            base.fwd_qk_banks(q[-n:], *inputs, s)
            soft(s, mask[-n:], p)
            base.fwd_pv_banks(p, *inputs, o)

        run_banks()
        for got, ref in ((s, gold_s), (p, gold_p), (o, gold_o)):
            exact(got, ref[-n:])
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
            run_banks()
        for tensor in (s, p, o):
            tensor.fill_(float("nan"))
        capture.replay()
        for got, ref in ((s, gold_s), (p, gold_p), (o, gold_o)):
            exact(got, ref[-n:])
        del capture

    def attend(n: int) -> torch.Tensor:
        return pa.attend(
            q[:n], pos[:n], valid[:n], sink, window_ring=ring, window_values=values[:n],
            ring_rows=len(ring), window=128, ratio=ratio, topk=topk[:n], packed=(store, source),
        )

    try:
        for n in (64, 959, 960, 1020, 1024, 4091, 4092):
            if n > len(q):
                continue
            pa._PACKED_PREFILL = pa._WARP_PASS = pa._LAST60 = pa._BANKS = False
            expected = attend(n)
            for packed in (False, True):
                for warp in (False, True):
                    for last in (False, True):
                        pa._PACKED_PREFILL, pa._WARP_PASS, pa._LAST60 = packed, warp, last
                        for banks in (False, True):
                            pa._BANKS = banks
                            exact(expected, attend(n))
    finally:
        pa._PACKED_PREFILL = pa._WARP_PASS = pa._LAST60 = pa._BANKS = True
    print("EXACT attention passes", layer, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 15, 29),
                        help="Use one process per layer under compute-sanitizer to bound retained memory.")
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    assert pa.MODE == 3 and pa._PACKED_PREFILL and pa._WARP_PASS and pa._LAST60 and pa._BANKS
    assert pa._PREFILL_IDS and pa._HOT_TAIL and ops._ATTN_FUSED
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in ((args.layer,) if args.layer is not None else (5, 15, 29)):
            verify(args.captures, layer)


if __name__ == "__main__":
    main()
