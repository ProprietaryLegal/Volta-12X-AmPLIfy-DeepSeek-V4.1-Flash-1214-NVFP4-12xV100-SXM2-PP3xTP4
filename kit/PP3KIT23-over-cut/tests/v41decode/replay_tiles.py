# SPDX-License-Identifier: Apache-2.0
"""1214 direct packed decode. Compare all writes against captures and kit 23."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import attention_ops as ops
from vllm.models.deepseek_v41 import keys_share


def equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def rejected(call: Callable[[], None], why: str) -> None:
    try:
        call()
    except RuntimeError as exc:
        if why not in str(exc):
            raise
    else:
        raise AssertionError(f"invalid arguments accepted, expected {why}")


def replay(root: Path, layer: int, *, graph: bool) -> None:
    d = torch.load(root / f"dec-{layer}.pt", map_location="cpu", weights_only=True)
    q, pos, valid, ring, values, ids, hot, sink, want, unused, expected = (
        d[k].cuda()
        for k in (
            "q",
            "pos",
            "valid",
            "ring",
            "values",
            "topk",
            "hot",
            "sink",
            "keys",
            "unused",
            "expected",
        )
    )
    ratio = int(d["ratio"])
    assert q.shape == (6, 16, 512) and ids.shape == (6, 512)
    assert ratio in (1, 2) and int(pos[-1] + 1) // ratio <= len(hot)
    assert want.shape == (6, 640, 512) and len(ring) == 256
    share = keys_share.buffers(8, q.device)
    assert share is not None
    old, mask, width = share.plan(ids, 6, 640, 128)
    assert width == 640
    s = q.new_empty((6, 16, 640), dtype=torch.float32)
    o = torch.empty_like(q)

    def baseline() -> None:
        torch.ops.v41k23.gather_hot(
            ring, values, pos, valid, ids, hot, old, mask, ratio, 0, 640
        )
        ops._attend_fused(q, old, mask, 512**-0.5, sink, o, s)

    def reset() -> None:
        old.fill_(float("nan"))
        mask.copy_(~unused)
        o.fill_(float("nan"))
        s.fill_(float("nan"))

    reset()
    baseline()
    equal(old, want)
    equal(mask, unused)
    equal(o, expected)
    scores = s.clone()
    probs = ops._attention_probs(scores, mask, sink, 512**-0.5)
    if not ops._TILE_KV6:
        assert not hasattr(torch.ops.v41decode, "tile_keys")
        if graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                baseline()
            reset()
            g.replay()
            equal(old, want)
            equal(mask, unused)
            equal(o, expected)
            equal(s, scores)
        print("KIT23", layer, ratio, flush=True)
        return
    tiled, _, grid = share.plan(ids, 6, 640, 128, layout=keys_share.Layout.TILE16)
    assert grid == 640 and old.data_ptr() == tiled.data_ptr()
    k = tiled.view(6, 40, 32, 16, 16)
    # Independent view transform of the original captured rows.
    kt = want.view(6, 40, 16, 32, 16).transpose(2, 3).contiguous()

    def gather(width: int) -> None:
        torch.ops.v41decode.tile_keys(
            ring, values, pos, valid, ids, hot, k, mask, ratio, width
        )

    def raw(width: int) -> None:
        gather(width)
        torch.ops.v41decode.qk6(q, k, s)
        torch.ops.v41decode.pv6(probs, k, o)

    def check() -> None:
        equal(k, kt)
        equal(mask, unused)
        equal(s, scores)
        equal(o, expected)

    def packed(width: int) -> None:
        ops._attend_tiled6(
            q, ring, values, pos, valid, ids, hot, tiled, mask, width, ratio, sink, o
        )

    reset()
    raw(640)
    check()
    assert share.plan(ids, 6, 640, 128, layout=keys_share.Layout.TILE16)[2] == 128
    k[:, 8:].neg_()
    mask[:, 128:].logical_not_()
    k[:, :8].fill_(float("nan"))
    mask[:, :128].logical_not_()
    gather(128)
    equal(k[:, :8], kt[:, :8])
    equal(k[:, 8:], -kt[:, 8:])
    equal(mask[:, :128], unused[:, :128])
    equal(mask[:, 128:], ~unused[:, 128:])
    reset()
    packed(640)
    equal(o, expected)
    equal(k, kt)
    equal(mask, unused)
    if graph:
        # Capture an initial fill followed by a window-only gather
        # in different streams, each using independent temporary storage.
        streams = [torch.cuda.Stream() for _ in range(8)]
        gs = []
        buffers = []
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                dest = torch.full_like(o, float("nan"))
                tmp = torch.full_like(tiled, float("nan"))
                dead = ~unused
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    for width in (640, 128):
                        ops._attend_tiled6(
                            q,
                            ring,
                            values,
                            pos,
                            valid,
                            ids,
                            hot,
                            tmp,
                            dead,
                            width,
                            ratio,
                            sink,
                            dest,
                        )
                gs.append(g)
                buffers.append((dest, tmp, dead))
        for stream, g in zip(streams, gs, strict=True):
            with torch.cuda.stream(stream):
                g.replay()
        for stream, (dest, tmp, dead) in zip(streams, buffers, strict=True):
            torch.cuda.current_stream().wait_stream(stream)
            equal(dest, expected)
            equal(tmp.view_as(kt), kt)
            equal(dead, unused)
        for width in (640, 128):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                raw(width)
            k[:, : width // 16].fill_(float("nan"))
            mask[:, :width].logical_not_()
            s.fill_(float("nan"))
            o.fill_(float("nan"))
            g.replay()
            check()
    rejected(lambda: gather(512), "full set or window")
    rejected(lambda: torch.ops.v41decode.qk6(q, old, s), "contiguous")
    rejected(lambda: torch.ops.v41decode.pv6(probs, old, o), "contiguous")
    for n in (0, 1, 2, 3, 4, 5, 7, 8):
        rows = torch.cat((q, q))[:n]
        rejected(lambda rows=rows: torch.ops.v41decode.qk6(rows, k, s), "contiguous")
    assert share.plan(ids, 6, 640, 128)[2] == 640
    print("TILED EXACT", layer, ratio, "graph", graph, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--expected", choices=("kit23", "tile"), required=True)
    a = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        raise RuntimeError("requires assertions and one V100")
    assert (
        ops._KEYS_SHARE
        and ops._ATTN_FUSED
        and ops._ATTN_CHAIN
        and ops._QK6
        and ops._PV_DECODE
    )
    assert ops._TILE_KV6 == (a.expected == "tile")
    v41k23.load()
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in (5, 15, 29):
            replay(a.root, layer, graph=a.graph)


if __name__ == "__main__":
    main()
