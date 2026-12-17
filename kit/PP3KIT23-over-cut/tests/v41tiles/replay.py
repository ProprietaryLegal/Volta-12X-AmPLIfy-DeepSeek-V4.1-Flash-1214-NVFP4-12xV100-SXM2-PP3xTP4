#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare both expert projections and the rank partial on captured 1214 inputs.

Run with the expert projection switches, EXPERT_REDUCE_PREFILL and
EXPERT_INTER_FULL on.
Inputs stay outside the checkout.
The reference calls the prior W13 and W2 directly, including the RB4 dispatch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import vllm._C  # noqa: F401
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_native as native


def exact(expected: torch.Tensor, got: torch.Tensor) -> None:
    assert expected.shape == got.shape and expected.dtype == got.dtype
    assert expected.isfinite().all()
    assert torch.equal(expected.view(torch.int16), got.view(torch.int16))


def snapshot(root: Path, name: str) -> dict[str, torch.Tensor]:
    return torch.load(root / (name + ".pt"), weights_only=True, map_location="cpu")


def verify(
    layer: native.NativeV41Moe, data: dict[str, torch.Tensor], rows: int
) -> None:
    x, ids, weights = (data[key][:rows].cuda() for key in ("x", "ids", "p"))
    assert x.shape == (rows, 5120) and ids.shape == weights.shape == (rows, 6)
    assert torch.equal(layer.slot_of_expert.cpu(), data["slot"])
    assert ids.max() < 384 and ids.min() >= 0
    prefill = rows > 6
    e, *routes = layer._groups(ids)[0]
    slots = rows * 6
    up, inter, down = (
        x.new_full((slots, width), float("nan")) for width in (1152, 576, 5120)
    )
    expected = torch.full(x.shape, float("nan"), dtype=torch.float32, device=x.device)
    args = (x, e.q13, e.s13, e.g1, *routes, 6, up, False, rows, 8, 1, int(e.order))
    if prefill:
        native.qrb.prefill_qpn(native.qrb.PrefillRb.RB4, *args)
    else:
        torch.ops._C.skinny_moe_qpn_sm70(*args)
    native.swig.swiglu_into(up, inter)
    torch.ops.v41qpn576.w2(
        inter, e.q2, e.s2, e.g2, *routes, 6, down, rows, 4 if prefill else 2
    )
    native._mtp_weighted_reduce(down, weights.contiguous(), expected)
    if 1024 <= rows <= 4096:
        # The activation must replace every element, even on graph replay
        # over storage containing NaNs from another use.
        scratch = layer._prefill_inter(rows, x.device)
        scratch.fill_(float("nan"))
        native.swig.swiglu_into(up, scratch)
        exact(inter, scratch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            native.swig.swiglu_into(up, scratch)
        scratch.fill_(float("nan"))
        graph.replay()
        exact(inter, scratch)
        del scratch, graph
    if 192 <= rows <= 4096:
        reduced = torch.full_like(expected, float("nan"))
        torch.ops.v41tiles.reduce_prefill(down, weights, reduced)
        exact(expected, reduced)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            torch.ops.v41tiles.reduce_prefill(down, weights, reduced)
        reduced.fill_(float("nan"))
        graph.replay()
        exact(expected, reduced)
        del graph
    for op, panel, six, gold, src, code, scale, gs in (
        (
            torch.ops.v41tiles.w13,
            torch.ops.v41tiles.w13_panels,
            torch.ops.v41tiles.w13_six,
            up,
            x,
            e.q13,
            e.s13,
            e.g1,
        ),
        (
            torch.ops.v41tiles.w2,
            torch.ops.v41tiles.w2_panels,
            torch.ops.v41tiles.w2_six,
            down,
            inter,
            e.q2,
            e.s2,
            e.g2,
        ),
    ):
        got = torch.full_like(gold, float("nan"))
        op(src, code, scale, gs, *routes, got)
        exact(gold, got)
        if rows == 6 or 192 <= rows <= 4096:
            if rows == 6:
                variants = (six,)
            elif gold is up:
                variants = (panel, torch.ops.v41tiles.w13_k64)
            else:
                variants = (panel,)
            for chosen in variants:
                got.fill_(float("nan"))
                chosen(src, code, scale, gs, *routes, got)
                exact(gold, got)
                recorded = torch.cuda.CUDAGraph()
                with torch.cuda.graph(recorded, stream=torch.cuda.current_stream()):
                    chosen(src, code, scale, gs, *routes, got)
                got.fill_(float("nan"))
                recorded.replay()
                exact(gold, got)
                del recorded
    if prefill:
        # Cover all combinations of legacy and new switches, including all
        # off, with the same real layer and its original RB4 reference.
        try:
            for legacy in (False, True):
                for panels in (False, True):
                    layer.tile_prefill, layer.expert_panels = legacy, panels
                    for wide in (False, True):
                        layer.w13_k64 = wide
                        for reduce in (False, True):
                            layer.reduce_prefill = reduce
                            for full in (False, True):
                                layer.inter_full = full
                                exact(expected, layer.forward_prefill(x, ids, weights))
        finally:
            layer.tile_prefill = layer.expert_panels = layer.w13_k64 = True
            layer.reduce_prefill = layer.inter_full = True
        return

    if rows == 6:
        try:
            for legacy in (False, True):
                for up_only in (False, True):
                    for down_only in (False, True):
                        layer.tile_decode = legacy
                        layer.six_w13, layer.six_w2 = up_only, down_only
                        exact(expected, layer.forward(x, ids, weights))
        finally:
            layer.tile_decode = layer.six_w13 = layer.six_w2 = True
    exact(expected, layer.forward(x, ids, weights))
    graph = torch.cuda.CUDAGraph()
    out = torch.empty_like(expected)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out.copy_(layer.forward(x, ids, weights))
    for tensor in (out, layer.y13, layer.inter, layer.y2, layer.out):
        tensor.fill_(float("nan"))
    graph.replay()
    exact(expected, out)


def replay(
    packs: Path, root: Path, index: int, selected: list[int] | None
) -> None:
    data = snapshot(root, f"dec-{index}")
    assert data["pos"].max() > 4000
    assert torch.equal(data["slot"].sort().values, torch.arange(384))
    layout = native.Layout.PACKED
    manifest = native._manifest_for_layout(packs, layout)
    assert manifest is not None
    raw = native.read_rank_experts(packs, index, 0, packed=manifest)
    physical = torch.from_numpy(raw[data["slot"].long().argsort().numpy()])
    bank = native.NativeExpertSet.from_raw(
        physical, torch.device("cuda:0"), layout=layout
    )
    del raw, physical
    layer = native.NativeV41Moe(
        bank,
        data["slot"].cuda(),
        6,
        group_plan=native.gplan.GroupPlan.KERNEL,
        swiglu=native.swig.Swiglu.KERNEL,
        prefill_swiglu=native.swig.Swiglu.KERNEL,
        prefill_rb=native.qrb.PrefillRb.RB4,
    )
    assert layer.tile_decode and layer.tile_prefill and layer.expert_panels
    assert layer.six_w13 and layer.six_w2 and layer.w13_k64
    assert layer.reduce_prefill and layer.inter_full
    if selected is not None and any(rows < 1 or rows > 4096 for rows in selected):
        raise ValueError("requested row count must be between 1 and 4096")
    decode = range(1, 7) if selected is None else [n for n in selected if n <= 6]
    for rows in decode:
        verify(layer, data, rows)
    if selected is None:
        prefill = [
            7, 12, 24, 63, 64, 127, 191, 192, 193,
            383, 384, 385, 512, 513, 1024, 2048, 4092, 4096,
        ] if index in (0, 5, 15, 29) else []
    else:
        prefill = [n for n in selected if n > 6]
    if prefill:
        pre = snapshot(root, f"pf-{index}")
        assert len(pre["x"]) >= 1024
        if len(pre["x"]) == 4092:
            # Extend a maximum public chunk to the scheduling limit using its
            # first four real rows. The first 4,092 remain unchanged.
            for name in ("x", "ids", "p"):
                pre[name] = torch.cat((pre[name], pre[name][:4]))
        for rows in prefill:
            if rows > len(pre["x"]):
                if selected is not None:
                    raise ValueError(f"layer {index} cannot supply {rows} rows")
                continue
            verify(layer, pre, rows)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() >> 20
            print(f"EXACT prefill layer {index} rows {rows} peak {peak} MiB", flush=True)
    print(f"EXACT layer {index}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument(
        "--layers", type=int, nargs="+", default=range(40), choices=range(40)
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        help="Only run these row counts. Use a fresh process per large prefill size under memcheck.",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        raise RuntimeError("requires assertions and one visible V100")
    with torch.cuda.stream(torch.cuda.Stream()):
        for index in args.layers:
            replay(args.packs, args.captures, index, args.rows)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
