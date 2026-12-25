# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_CONTEXT_ROWS: every drafter row that can be read is written."""

import random
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41 import dspark
from vllm.models.deepseek_v41.draft_context import (
    DRAFT_WINDOW,
    MIN_SHARE_ROWS,
    MIN_SPLIT_ROWS,
    RANKS,
    ContextShare,
    keep_rows,
)
from vllm.v1.core.sched.v41_store import saved_pages

REACH, WINDOW = 124, 134  # the scheduler's default and sliding_window + 6


def written(chunks, keep):
    """Positions the drafter writes over a prompt read in ``chunks``."""
    rows, start = set(), 0
    for tokens in chunks:
        shares = [ContextShare.plan(tokens, keep, rank) for rank in range(RANKS)]
        if shares[0] is None:
            assert shares == [None] * RANKS
            part = range(tokens)
        else:
            part = [r for s in shares for r in range(s.begin, s.end)]
            assert part == list(range(shares[0].first, tokens))
        rows.update(start + r for r in part)
        start += tokens
    return rows, start


def test_no_share_is_shorter_than_the_measured_limit():
    # 16 is a measurement on one card, not a value of the code.
    assert MIN_SHARE_ROWS == 16
    for keep in (MIN_SPLIT_ROWS, 256, 320, 448):
        for tokens in range(1, 4097):
            shares = [ContextShare.plan(tokens, keep, r) for r in range(RANKS)]
            if shares[0] is not None:
                assert min(s.end - s.begin for s in shares) >= 16, (tokens, keep)


@pytest.mark.parametrize("block", [16, 32, 64])
def test_every_reachable_row_is_written_from_any_chunk_end(block):
    keep = keep_rows(REACH, WINDOW, block, block)
    draw = random.Random(1223)
    cases = [
        [4092] * 3 + [2168, 1024, 1024, 1024],
        [893],
        [4092, 1],
        [4092, 63, 64, 65],
        [4092, 79, 80, 81],
        [1024, 5, 5, 5],
        [keep],
        [keep + 1],
    ]
    cases += [
        [draw.choice([1, 7, 63, 65, 79, 80, 300, 893, 4092]) for _ in range(6)]
        for _ in range(200)
    ]
    for chunks in cases:
        for stop in range(1, len(chunks) + 1):  # an abort leaves any chunk last
            rows, end = written(chunks[:stop], keep)
            # A hit at h in [end - REACH, end] reads the window before h.
            low = max(0, end - REACH - DRAFT_WINDOW)
            assert set(range(low, end)) <= rows, (chunks[:stop], low)
        begin = end - chunks[-1]
        pages = saved_pages(end, block, WINDOW, block, begin)
        saved = range(pages.start * block, end)
        assert set(saved) <= rows, (chunks, saved)


def test_a_smaller_keep_would_miss_a_reachable_row():
    rows, end = written([4092], REACH + DRAFT_WINDOW - 4)
    assert not set(range(end - REACH - DRAFT_WINDOW, end)) <= rows


@pytest.mark.parametrize("tokens", range(1, 700))
def test_each_rank_stays_on_the_long_kernels(tokens):
    shares = [ContextShare.plan(tokens, 320, rank) for rank in range(RANKS)]
    if tokens < MIN_SPLIT_ROWS:
        assert shares == [None] * RANKS
        return
    assert all(s.end - s.begin > 8 for s in shares)
    assert all(s.end - s.begin == s.width for s in shares[:-1])


@pytest.mark.parametrize("bad", [(0, 134, 16, 16), (124, 127, 16, 16)])
def test_keep_rows_refuses_an_impossible_geometry(bad):
    with pytest.raises(ValueError):
        keep_rows(*bad)


@pytest.mark.parametrize("tokens", [80, 81, 321, 893, 4092])
def test_the_divided_chunk_stores_the_bytes_of_the_whole_one(monkeypatch, tokens):
    """The real store_prompt_context and the real per-row order of operations;
    the CUDA-only row kernels are replaced by per-row CPU arithmetic."""
    torch.manual_seed(0)
    weight = torch.randn(3 * 32, 512)
    names = [f"layers.{i}" for i in range(3)]
    monkeypatch.setattr(dspark, "attention_qdq", lambda x: (x * 8).round() / 8)
    monkeypatch.setattr(dspark, "apply_rope", lambda x, p, t: x * (p[:, None] % 7 + 1))

    def insert(cache, values, slots):
        assert values.is_contiguous() and values.shape == (slots.numel(), 512)
        keep = slots >= 0
        cache.view(-1, 512)[slots[keep]] = values[keep]

    monkeypatch.setattr(dspark, "insert_context_slots", insert)

    def model():
        layers = [
            SimpleNamespace(
                attn=SimpleNamespace(
                    wkv=lambda s, i=i: s * (i + 1),
                    kv_norm=lambda s: s + 0.5,
                    window_cache=SimpleNamespace(
                        kv_cache=torch.full((300, 16, 512), float("nan")), prefix=n
                    ),
                )
            )
            for i, n in enumerate(names)
        ]
        return SimpleNamespace(
            layers=layers,
            rope=None,
            combine_hidden_states=lambda x: torch.stack([r @ weight for r in x]),
        )

    taps = [torch.randn(tokens, 32) for _ in range(3)]
    positions = torch.arange(tokens) + 128000
    slots = {n: torch.randperm(4800)[:tokens] for n in names}
    slots[names[1]][-1] = -1  # an unwritable row stays unwritten

    whole = model()
    dspark.V41DraftModel.precompute_and_store_context_kv(
        whole, whole.combine_hidden_states(torch.cat(taps, -1)), positions, slots
    )
    shares = [ContextShare.plan(tokens, 320, rank) for rank in range(RANKS)]
    parts = []
    monkeypatch.setattr(
        dspark,
        "tensor_model_parallel_all_gather",
        lambda x, dim: parts.append(x) or x.new_zeros(4 * len(x), x.shape[1]),
    )
    for share in shares:
        dspark.V41DraftModel.store_prompt_context(model(), taps, positions, slots, share)
    assert len({p.shape for p in parts}) == 1  # equal transfers on every rank
    monkeypatch.setattr(
        dspark, "tensor_model_parallel_all_gather", lambda x, dim: torch.cat(parts)
    )
    first = shares[0].first
    for share in shares:
        divided = model()
        dspark.V41DraftModel.store_prompt_context(
            divided, taps, positions, slots, share
        )
        for a, b, name in zip(whole.layers, divided.layers, names):
            want = a.attn.window_cache.kv_cache.view(-1, 512)
            have = b.attn.window_cache.kv_cache.view(-1, 512)
            at = slots[name][first:]
            assert torch.equal(want[at[at >= 0]], have[at[at >= 0]])
            dropped = slots[name][:first]
            assert have[dropped[dropped >= 0]].isnan().all()  # really not computed
