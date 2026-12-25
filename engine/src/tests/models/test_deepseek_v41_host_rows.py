# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_HOST_ROWS: the host copy of a prompt chunk's packed KV rows.

On CPU (TRITON_INTERPRET=1) the packing kernel cannot run (inline assembly),
so a stand-in writes known bytes to the hot ring and the new copy is judged by
arithmetic: host row c equals hot row c % ring for every valid row that
completes at its ratio, and no other host byte changes. On a card the last
test compares the whole call with the direct write that serves.
"""

import os
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

from vllm.models.deepseek_v41 import kv_store  # noqa: E402
from vllm.models.deepseek_v41.kv_pack import C_ROW  # noqa: E402

# Both sides of the 8-row threshold, an odd start, a ring that wraps inside
# the chunk (32 rows from 24), a chunk the ring cannot hold.
CASES = ((8, 6, 64), (9, 6, 64), (17, 5, 64), (20, 24, 32), (20, 0, 8))


def _store(ratio, rank, hot_rows, rows, device="cpu"):
    return SimpleNamespace(
        hot={2: torch.full((hot_rows, C_ROW), 0xA5, dtype=torch.uint8, device=device)},
        host={2: torch.full((rows, C_ROW), 0xA5, dtype=torch.uint8, device=device)},
        hot_rows={2: hot_rows},
        sources={2: ratio},
        rank=rank,
    )


def _complete(start, valid, ratio):
    return [
        (start + i) // ratio
        for i, ok in enumerate(valid.tolist())
        if ok and (start + i + 1) % ratio == 0
    ]


@pytest.mark.skipif(torch.cuda.is_available(), reason="interpreter test")
@pytest.mark.parametrize("rank", (0, 1))
@pytest.mark.parametrize("ratio", (1, 2))
@pytest.mark.parametrize("tokens,start,hot_rows", CASES)
def test_rows_reach_the_host(tokens, start, hot_rows, ratio, rank, monkeypatch):
    direct = []

    class Pack:
        def __getitem__(self, grid):
            assert grid == (tokens, 32)
            return self

        def __call__(self, x, positions, valid, hot, host, ring, RATIO, WRITE_HOST):
            direct.append(WRITE_HOST)
            for c in _complete(start, valid, RATIO):
                hot[c % ring] = (torch.arange(C_ROW) * 7 + c * 13 + 1).to(torch.uint8)

    monkeypatch.setattr(kv_store, "_insert_c", Pack())
    monkeypatch.setattr(kv_store, "_HOST_ROWS", True)
    valid = torch.ones(tokens, dtype=torch.bool)
    valid[tokens // 2] = False
    store = _store(ratio, rank, hot_rows, (start + tokens) // ratio + 2)
    kv_store.V41PackedKV.insert_compressed(
        store, 2, torch.zeros(tokens, 512).half(), torch.arange(start, start + tokens), valid
    )
    copies = tokens > 8 and tokens <= hot_rows * ratio
    assert direct == [rank == 0 and not copies]
    expected = torch.full_like(store.host[2], 0xA5)
    if rank == 0 and copies:
        for c in _complete(start, valid, ratio):
            expected[c] = (torch.arange(C_ROW) * 7 + c * 13 + 1).to(torch.uint8)
    assert torch.equal(store.host[2], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("ratio", (1, 2))
@pytest.mark.parametrize(
    "tokens,start,hot_rows",
    (*CASES, (877, 128_001, 1 << 18), (1024, 3, 1 << 18), (4092, 4092, 1 << 18), (4096, 0, 1 << 18)),
)
def test_same_bytes_as_the_direct_write(tokens, start, hot_rows, ratio, monkeypatch):
    x = (torch.randn(tokens, 512, device="cuda") * 3).half()
    x[1] = 0  # a zero row packs with the smallest scale, not with zeros
    valid = torch.ones(tokens, dtype=torch.bool, device="cuda")
    valid[tokens // 2] = False
    positions = torch.arange(start, start + tokens, device="cuda")
    for rank in (0, 1):
        got = []
        for switch in (False, True):
            monkeypatch.setattr(kv_store, "_HOST_ROWS", switch)
            store = _store(ratio, rank, hot_rows, (start + tokens) // ratio + 2, "cuda")
            kv_store.V41PackedKV.insert_compressed(store, 2, x, positions, valid)
            got.append((store.hot[2], store.host[2]))
        assert torch.equal(got[0][0], got[1][0])
        assert torch.equal(got[0][1], got[1][1])
        written = (got[1][1] != 0xA5).any(1).nonzero()[:, 0].tolist()
        assert written == (_complete(start, valid, ratio) if rank == 0 else [])
