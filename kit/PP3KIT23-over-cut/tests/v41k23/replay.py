#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check 1214's resident plan, gate, scores and values against the previous operators.

Run in the serving venv with the K23 switches on. The reference for the plan
is arithmetic on captured route indices, independently of either GPU kernel.
Inputs, routes and output tensors stay outside the repository.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import triton
from vllm.model_executor.kernels import v41k23
from vllm.model_executor.kernels.mhc import deepseek_v41 as mhc
from vllm.model_executor.kernels.mhc import deepseek_v41_router as router
from vllm.models.deepseek_v41 import attention_ops as ops
from vllm.models.deepseek_v41 import prefill_fused_attn as pa


def exact(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a).all()
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def plan(d: dict[str, torch.Tensor], m: int) -> None:
    ids = d["ids"][:m]
    slot = d["slot"]
    assert ids.shape == (m, 6) and slot.shape == (384,)
    assert ids.max() < 384 and ids.min() >= 0
    n = 6 * m
    keys = slot[ids.long()].flatten().tolist()
    order = sorted(range(n), key=keys.__getitem__)
    starts = [i for i, j in enumerate(order) if i == 0 or keys[j] != keys[order[i - 1]]]
    groups = [keys[order[i]] for i in starts]
    expected = (order, groups + [0] * (n - len(groups)), starts + [n] * (n + 1 - len(groups)))
    out = [torch.full((len(v),), -1, device="cuda", dtype=torch.int32) for v in expected]
    op = torch.ops.v41k23.group6 if m == 6 else torch.ops.v41k23.group_prefill
    op(ids.cuda(), slot.cuda(), *out)
    for a, b in zip(expected, out, strict=True):
        assert a == b.tolist()


def gate(d: dict[str, torch.Tensor]) -> None:
    x, w, b = (d[k].cuda() for k in ("x", "w", "bias"))
    assert mhc._GATE6 and not mhc._COL_PROJECTION and not mhc._GATE_COLS
    ref = torch.full((6, 384), float("nan"), dtype=torch.float32, device=x.device)
    mhc._row_projection[(6, 384)](
        x, w, ref, K=5120, N=384, NORMALIZE=False, EPS=1e-20, BLOCK=1024, enable_fp_fusion=False
    )
    got = mhc.fp32_projection(x, w)
    exact(ref, got)
    router.route_topk(got, b, 6, 1.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        scores = mhc.fp32_projection(x, w)
        p, ids = router.route_topk(scores, b, 6, 1.5)
    scores.fill_(float("nan"))
    p.fill_(float("nan"))
    ids.fill_(-1)
    graph.replay()
    exact(ref, scores)
    exact(d["p"].cuda(), p)
    exact(d["ids"].cuda(), ids)


def attention(d: dict[str, torch.Tensor], small: bool) -> None:
    pos, valid, ring, values, hot, sink, topk = (
        d[k].cuda() for k in ("pos", "valid", "ring", "values", "hot", "sink", "topk")
    )
    rows = torch.cat((ring, values))
    w = pa.window_ids(pos, valid, len(ring), 128)
    c = pa.compressed_ids(pos, valid, topk, int(d["ratio"].item()), len(hot))
    assert pa._PACKED_PREFILL and c.shape[1] == 512
    whole = len(pos) // 64 * 64
    assert whole >= 64
    old, new = pa.extension(), torch.ops.v41k23
    for first in range(0, whole, pa.SLICE3):
        last = min(whole, first + pa.SLICE3)
        if small:
            first, last = whole - 64, whole
        n = last - first
        q = d["q"][first:last].cuda()
        inputs = (rows, w[first:last], hot, c[first:last])
        unused = torch.cat((inputs[1], inputs[3]), dim=1) < 0
        scores = torch.full((n, 16, 640), float("nan"), device=q.device, dtype=torch.float32)
        got = torch.full_like(scores, float("nan"))
        old.fwd_qk(q, *inputs, scores)
        new.fwd_qk(q, *inputs, got)
        exact(scores, got)
        p = torch.empty_like(scores, dtype=torch.float16)
        ops._sink_softmax[(n * 16,)](
            scores, unused, sink, p, 512**-0.5, HEADS=16, WIDTH=640,
            BLOCK=triton.next_power_of_2(640), num_warps=4
        )
        ref = torch.full_like(q, float("nan"))
        result = torch.full_like(q, float("nan"))
        old.fwd_pv(p, *inputs, ref)
        new.fwd_pv(p, *inputs, result)
        exact(ref, result)
        if small:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--small", action="store_true", help="one of each kernel under compute-sanitizer")
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in ([5] if args.small else range(40)):
            d = torch.load(args.root / f"dec-{i}.pt", map_location="cpu", weights_only=True)
            plan(d, 6)
            gate(d)
            if i in (0, 5, 15, 29):
                d = torch.load(args.root / f"pf-{i}.pt", map_location="cpu", weights_only=True)
                for m in (7, 36, 85, 86, 170, 171, 512, 1024, len(d["x"])):
                    plan(d, m)
                if i != 0:
                    attention(d, args.small)
            print(f"EXACT layer {i}", flush=True)


if __name__ == "__main__":
    main()
