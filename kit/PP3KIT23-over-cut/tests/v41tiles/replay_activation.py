#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay real 1214 W13 values, activation and complete expert outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import vllm._C  # noqa: F401
from replay import exact, native, snapshot


def test_activation(
    layer: native.NativeV41Moe, data: dict[str, torch.Tensor], rows: int
) -> None:
    x, ids, p = (data[k][:rows].cuda() for k in ("x", "ids", "p"))
    assert x.shape == (rows, 5120) and ids.shape == p.shape == (rows, 6)
    e, *plan = layer._groups(ids)[0]
    up = x.new_empty((rows * 6, 1152))
    args = (x, e.q13, e.s13, e.g1, *plan, 6, up, False, rows, 8, 1, int(e.order))
    prefill = rows > 6
    if prefill:
        native.qrb.prefill_qpn(native.qrb.PrefillRb.RB4, *args)
    else:
        torch.ops._C.skinny_moe_qpn_sm70(*args)
    ref = x.new_empty((rows * 6, 576))
    native.swig.swiglu_into(up, ref)
    out = torch.full_like(ref, float("nan"))
    op = torch.ops.v41tiles.swiglu
    op(up, out)
    exact(ref, out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        op(up, out)
    out.fill_(float("nan"))
    g.replay()
    exact(ref, out)
    attr = "act_prefill" if prefill else "act6"
    forward = layer.forward_prefill if prefill else layer.forward
    assert getattr(layer, attr)
    setattr(layer, attr, False)
    try:
        expected = forward(x, ids, p).clone()
    finally:
        setattr(layer, attr, True)
    actual = forward(x, ids, p)
    exact(expected, actual)
    if not prefill:
        exact(ref, layer.inter[:36])
    print("EXACT activation and layer", rows, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument(
        "--layers", type=int, nargs="+", default=range(40), choices=range(40)
    )
    parser.add_argument("--edges", action="store_true")
    args = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        raise RuntimeError("requires assertions and one visible V100")
    with torch.cuda.stream(torch.cuda.Stream()):
        for index in args.layers:
            run(args.packs, args.captures, index, args.edges)


def run(packs: Path, root: Path, index: int, edges: bool) -> None:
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
    assert layer.six_w13 and layer.six_w2
    test_activation(layer, data, 6)
    if index in (0, 5, 15, 29):
        pre = snapshot(root, f"pf-{index}")
        assert len(pre["x"]) >= 36
        for rows in (7, 36) if edges else range(7, 37):
            test_activation(layer, pre, rows)
    print(f"EXACT layer {index}", flush=True)


if __name__ == "__main__":
    main()
