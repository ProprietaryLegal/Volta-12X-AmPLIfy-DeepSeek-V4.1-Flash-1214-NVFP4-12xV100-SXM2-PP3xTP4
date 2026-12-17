#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check resident attention and both RoPE directions on public 1214 captures.

Requires one visible V100. Load only tensors from the two rank-zero snapshot
directories and three norm vectors from the target GGUF. Keep all data local.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from vllm.model_executor.kernels import v41k23
from vllm.models.deepseek_v41 import attention_ops as ops
from vllm.models.deepseek_v41 import attn_fuse, keys_share, prefill_scratch, quant_rope
from vllm.models.deepseek_v41 import prefill_fused_attn as pa
from vllm.transformers_utils.gguf_tensor_reader import GGUFReader


def exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def rows(d: dict[str, torch.Tensor], first: int, n: int, decode: bool) -> None:
    end = first + n
    p, valid, idx, values = (d[k][:end] for k in ("pos", "valid", "topk", "values"))
    hot, ring = d["hot"], d["ring"]
    ratio = int(d["ratio"].item())
    assert len(p) == end and int(p.max() + 1) // ratio <= len(hot)
    keys = torch.empty((n, 640, 512), device=p.device, dtype=torch.half)
    mask = torch.empty((n, 640), device=p.device, dtype=torch.bool)
    if decode:
        assert first == 0
        want = d["keys"][:n]
        unused = d["unused"][:n]
    else:
        ops._gather_attention_packed[(n, 640)](
            ring, values, p, hot, hot, hot, p[first:], valid[first:], idx[first:], keys,
            mask, len(hot), end, RATIO=ratio, WINDOW=128, TOPK=512, RING=256, SELECTED=False,
        )
        want, unused = keys.clone(), mask.clone()

    width = 640
    if decode:
        share = keys_share.buffers(8, p.device)
        assert share is not None
        share.filled()
        keys, mask, width = share.plan(idx, n, 640, 128)
        assert width == 640

    def gather() -> None:
        torch.ops.v41k23.gather_hot(ring, values, p, valid, idx, hot, keys, mask, ratio, first, width)

    keys.fill_(float("nan"))
    mask.copy_(~unused)
    gather()
    exact(keys, want)
    exact(mask, unused)
    if decode:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gather()
        keys.fill_(float("nan"))
        mask.copy_(~unused)
        graph.replay()
        exact(keys, want)
        exact(mask, unused)
        keys, mask, width = share.plan(idx, n, 640, 128)
        assert width == 128
        keys[:, :128].fill_(float("nan"))
        mask[:, :128].logical_not_()
        # Mark a whole shared lane so an accidental rewrite cannot pass.
        keys[:, 128:].neg_()
        mask[:, 128:].logical_not_()
        gather()
        exact(keys[:, :128], want[:, :128])
        exact(mask[:, :128], unused[:, :128])
        exact(keys[:, 128:], -want[:, 128:])
        exact(mask[:, 128:], ~unused[:, 128:])
        share.filled()
        keys, mask, width = share.plan(idx, n, 640, 128)
        assert width == 640
        gather()
        exact(keys, want)
        exact(mask, unused)
        if n == 6:
            out = torch.empty_like(d["q"])
            scores = torch.empty((n, 16, 640), dtype=torch.float32, device=p.device)
            ops._attend_fused(d["q"], keys, mask, 512**-0.5, d["sink"], out, scores)
            exact(out, d["expected"])


def prefill(d: dict[str, torch.Tensor], n: int) -> None:
    q, p, valid, idx, values = (d[k][:n] for k in ("q", "pos", "valid", "topk", "values"))
    hot, ring, sink = d["hot"], d["ring"], d["sink"]
    ratio = int(d["ratio"].item())
    win = pa.window_ids(p, valid, len(ring), 128)
    packed = pa.compressed_ids(p, valid, idx, ratio, len(hot))
    mask = torch.cat([win, packed], 1) < 0
    new_w, new_c, new_m = ~win, ~packed, ~mask
    torch.ops.v41k23.setup_indices(p, valid, idx, new_w, new_c, new_m, len(hot), ratio)
    for got, ref in ((new_w, win), (new_c, packed), (new_m, mask)):
        exact(got, ref)
    m = n - n % 64
    if not m:
        return
    src = torch.cat([ring, values])
    before = torch.empty_like(q[:m])
    after = torch.full_like(before, float("nan"))
    pa._attend_bitwise(pa.extension(), q[:m], src, win[:m], hot, packed[:m], sink, before)
    pa._attend_bitwise(torch.ops.v41k23, q[:m], src, new_w[:m], hot, new_c[:m], sink, after, new_m[:m])
    exact(after, before)
    with torch.device(q.device):
        table = quant_rope.rope_table(max_length=16384, compressed=True)
    rotated = quant_rope.apply_rope(before, p[:m], table, inverse=True)
    gold = quant_rope.attention_qdq(rotated.reshape(m, 2, 4096))
    got = prefill_scratch.reuse_attention_output(after, p[:m], table, 2)
    assert got.data_ptr() == after.data_ptr()
    exact(got, gold)


def transform(root: Path, layer: int, weight: torch.Tensor, d: dict[str, torch.Tensor]) -> None:
    calls = [torch.load(f, weights_only=True, map_location="cpu") for f in root.glob(f"dense-{layer}-*.pt")]
    qkv, query, projection = [
        next(c for c in calls if c["role"] == role) for role in ("qkv", "q_b", "wo_a")
    ]
    q = query["views"][0].view(6, 16, 512).cuda()
    kv = qkv["views"][1].cuda()
    target = projection["x"].view(6, 2, 4096).cuda()
    for length in (1, 16384):
        with torch.device(q.device):
            table = quant_rope.rope_table(max_length=length, compressed=True)
        for n in range(1, 7):
            p, x, values, valid = (d[k][:n] for k in ("pos", "expected", "values", "valid"))
            args = (q[:n], kv[:n], weight, 1.0e-20, p, table)
            old = attn_fuse._prep_launch(*args)
            new = attn_fuse.attn_prep(*args)
            assert new is not None
            exact(new[0], old[0])
            exact(new[1], old[1])
            old_ring, new_ring = d["ring"].clone(), d["ring"].clone()
            ref = attn_fuse._post_launch(x, p, table, 2, old_ring, values, valid)
            got = attn_fuse.attn_post(x, p, table, 2, new_ring, values, valid)
            assert got is not None
            exact(got, ref)
            assert torch.equal(new_ring.view(torch.uint8), old_ring.view(torch.uint8))
            if length == 16384:
                exact(new[0], d["q"][:n])
                exact(new[1], values)
                exact(got, target[:n])


def read(path: Path) -> dict[str, torch.Tensor]:
    names = {"q", "pos", "topk", "valid", "ring", "values", "hot", "sink", "ratio", "keys", "unused", "expected"}
    return {k: v.cuda() for k, v in torch.load(path, map_location="cpu", weights_only=True).items() if k in names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decode", type=Path)
    parser.add_argument("prefill", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires assertions and one visible V100")
    assert attn_fuse._PREP_REGISTER and attn_fuse._POST_REGISTER and prefill_scratch._POST_REGISTER
    assert pa._PREFILL_IDS and pa._HOT_TAIL and pa._PACKED_PREFILL and ops._ATTN_CHAIN
    v41k23.load()
    layers = (5,) if args.small else (5, 15, 29)
    targets = {f"blk.{i}.attn_kv_a_norm.weight": i for i in layers}
    norms = {
        targets[t.name]: torch.from_numpy(t.data.copy()).cuda()
        for t in GGUFReader(str(args.gguf)).tensors if t.name in targets
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in layers:
            d = read(args.decode / f"dec-{i}.pt")
            for n in range(1, 7):
                rows(d, 0, n, True)
            transform(args.decode, i, norms[i], d)
            d = read(args.prefill / f"pf-{i}.pt")
            m = len(d["q"])
            for n in (1, 8, 16, 36, 63):
                rows(d, 0, n, False)
            tail = m % 64 or 64
            rows(d, m - tail, tail, False)
            for n in ((36, 64) if args.small else (36, 64, 1024, m)):
                prefill(d, n)
            print("EXACT 1214 resident gather, mask, indices, attention, both rotations", i)


if __name__ == "__main__":
    main()
