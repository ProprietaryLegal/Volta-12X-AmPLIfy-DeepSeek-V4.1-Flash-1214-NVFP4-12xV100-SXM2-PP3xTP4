# SPDX-License-Identifier: Apache-2.0
"""Replay six-row preparation with captured 1214 projections and guarded scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import attn_fuse, dense_tm, prepare_side, quant_rope
from vllm.models.deepseek_v41.norm import short_rms_norm
from vllm.transformers_utils.gguf_tensor_reader import GGUFReader


def equal(actual: Tensor, expected: Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def load(
    source: Path, layer: int, role: str
) -> tuple[dense_tm.SmallM, Tensor, list[Tensor]]:
    records = (
        torch.load(p, weights_only=True, map_location="cpu")
        for p in sorted(source.glob(f"dense-{layer}-*.pt"))
    )
    (d,) = (record for record in records if record["role"] == role)
    parts = [
        ([d[key][i].cuda() for key in ("codes", "high", "scale")], d["fmt"], width)
        for i, width in enumerate(d["widths"])
    ]
    runner = dense_tm.SmallM(parts, d["k"], role=role, x_offsets=d["x_offsets"])
    assert runner.use_x and runner.dense6
    return runner, d["x"].cuda().contiguous(), [v.cuda() for v in d["views"]]


def replay(
    root: Path, norms: dict[str, Tensor], layer: int, side: torch.cuda.Stream
) -> None:
    source = root / "dtap-captures"
    dec = torch.load(source / f"dec-{layer}.pt", weights_only=True, map_location="cpu")
    qkv, x, (lo, latent) = load(source, layer, "qkv")
    qb, normalized, (hi,) = load(source, layer, "q_b")
    q_weight, kv_weight = (
        norms[f"blk.{layer}.attn_{part}_a_norm.weight"] for part in ("q", "kv")
    )
    positions, want_q, want_window = (dec[k].cuda() for k in ("pos", "q", "values"))
    with torch.device(x.device):
        table = quant_rope.rope_table(max_length=16384, compressed=True)

    # Independent work under the preparation. The index capture is a
    # different layer of the same ratio. No IPC, rank operations or store.
    ratio = int(dec["ratio"])
    idx = 2 if ratio == 2 else 20
    d = torch.load(
        root / "xtap-captures" / f"decode-{idx}.pt",
        weights_only=True,
        map_location="cpu",
    )
    q, w, pos, keys, partial = (
        d[k].cuda() for k in ("q", "w", "pos", "keys", "partial")
    )
    assert ratio == int(d["ratio"])
    scores = q.new_empty((6, d["width"]))
    counts = torch.zeros(4, device=x.device, dtype=torch.int64)

    def project() -> tuple[Tensor, Tensor]:
        a, b = qkv(x)
        return short_rms_norm(a, q_weight, 1.0e-20), b

    def prepare(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        high = qb(u)[0].view(6, 16, 512)
        pair = attn_fuse.attn_prep(high, v, kv_weight, 1.0e-20, positions, table)
        assert pair is not None
        return pair

    def score() -> None:
        torch.ops.v41k23.score6(scores, q, w, keys, pos, ratio, counts)

    def sequence(overlap: bool) -> tuple[Tensor, Tensor, Tensor]:
        if overlap:
            job = prepare_side.launch(side, project, prepare)
            score()
            job.wait_for_index()
            low = job.normalized.clone()
            job.wait_for_attention()
            query, window = job.query, job.window
        else:
            norm, kv = project()
            query, window = prepare(norm, kv)
            score()
            low = norm.clone()
        return low, query.clone(), window.clone()

    a, b = qkv(x)
    equal(a, lo)
    equal(b, latent)
    equal(qb(normalized)[0], hi)
    expected = (normalized, want_q, want_window)
    for overlap in (False, True):
        sequence(overlap)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            got = sequence(overlap)
        for _ in range(16):
            for value in (*got, scores):
                value.fill_(float("nan"))
            graph.replay()
            for actual, target in zip(got, expected, strict=True):
                equal(actual, target)
            equal(scores[:, : len(keys)], partial)
        print("EXACT prep", layer, "overlap", overlap, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        raise RuntimeError("requires assertions and one V100")
    assert attn_fuse._PREP_REGISTER and attn_fuse.FUSE_ATTN_PREP
    v41k23.load()
    layers = (5, 15, 29)
    wanted = {
        f"blk.{i}.attn_{part}_a_norm.weight" for i in layers for part in ("q", "kv")
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        norms = {
            t.name: torch.from_numpy(t.data.copy()).cuda()
            for t in GGUFReader(str(args.gguf)).tensors
            if t.name in wanted
        }
        side = torch.cuda.Stream()
        for layer in layers:
            replay(args.root, norms, layer, side)


if __name__ == "__main__":
    main()
