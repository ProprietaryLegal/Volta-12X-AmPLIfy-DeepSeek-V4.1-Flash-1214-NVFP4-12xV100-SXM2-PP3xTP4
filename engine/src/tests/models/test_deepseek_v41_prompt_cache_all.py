# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PROMPT_CACHE=3: which FP16 matrices are borrowed, for how long and
at which row counts. Byte equality needs a V100: the lane's half_scan.py."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import kv_pages, prompt_cache as pc

MIB = 1 << 20
ALL = frozenset(pc.Half)


@pytest.mark.parametrize(
    "layers, engrams, unused, kinds, mib",
    [
        # 14 layers x (40 + 11.25) + 2 x 75 = 867.5: X with everything
        (14, 2, 890, ALL, 868),
        (14, 2, 868, ALL, 868),
        # 24.0 ms (joined) + 15.4 (pairs) beat 24.0 + 5.6 (Engram): 717.5 MiB
        (14, 2, 867, {pc.Half.JOINED, pc.Half.PAIRS}, 718),
        (14, 2, 717, {pc.Half.JOINED, pc.Half.ENGRAM}, 308),
        (14, 2, 307, {pc.Half.JOINED}, 158),
        (14, 2, 157, {pc.Half.ENGRAM}, 150),
        (14, 2, 149, set(), 0),
        # Y holds no Engram; P has 12 layers
        (14, 0, 2136, {pc.Half.JOINED, pc.Half.PAIRS}, 718),
        (12, 0, 890, {pc.Half.JOINED, pc.Half.PAIRS}, 616),
        (12, 0, 0, set(), 0),
        # five stages, four slots: layers 0-7 with layer 1's Engram, one ratio-2
        # source of 89 MiB a slot: 8 x 40 + 75 is over 356, 8 x 11.25 + 75 fits
        # (16.4 ms a chunk), 8 x 40 alone gives 8.8
        (8, 1, 356, {pc.Half.JOINED, pc.Half.ENGRAM}, 166),
        # layers 8-13 with layer 14's Engram: 13.0 ms of joined and Engram
        # (142.5 MiB) against 16.8 of joined and pairs (307.5)
        (6, 1, 356, {pc.Half.JOINED, pc.Half.PAIRS}, 308),
        (14, 0, 1068, {pc.Half.JOINED, pc.Half.PAIRS}, 718),
    ],
)
def test_choose(layers, engrams, unused, kinds, mib):
    assert pc.choose(layers, engrams, unused * MIB) == (frozenset(kinds), mib * MIB)


WQ_B, WO_B, ENGRAM = (1280, 8192, 1), (2048, 5120, 1), (6144, 6400, 1)


@pytest.mark.parametrize(
    "exact, rows, at",
    [
        # half_scan.py on four V100s, 18:49Z; padding only while still faster
        (pc._JOINED, 4092, 4092),
        (pc._JOINED, 2168, 2168),
        (pc._JOINED, 3069, 3713),
        (pc._JOINED, 1023, 1665),
        (pc._JOINED, 877, 1665),
        (pc._JOINED, 832, None),  # 1,665 is more than twice 832
        (pc._JOINED, 4097, None),
        (pc._EXACT[WQ_B], 64, None),
        (pc._EXACT[WQ_B], 877, 877),
        (pc._EXACT[WQ_B], 897, 937),
        (pc._EXACT[WO_B], 1025, 1217),
        (pc._EXACT[WO_B], 1024, 1024),
        (pc._EXACT[WO_B], 2168, 2168),
        (pc._EXACT[ENGRAM], 65, None),
        (pc._EXACT[ENGRAM], 877, 1025),
        (pc._EXACT[ENGRAM], 2168, 2177),
        (pc._EXACT[ENGRAM], 4092, 4092),
    ],
)
def test_exact_count(exact, rows, at):
    assert exact.count(rows) == at


@pytest.mark.parametrize("exact", [pc._JOINED, *pc._EXACT.values()])
def test_every_count_lands_in_a_measured_range(exact):
    for rows in range(1, 9000):
        n = exact.count(rows)
        if n is not None:
            assert rows <= n <= rows * exact.stretch
            assert any(a <= n <= b for a, b in exact.rows)


def test_padding_keeps_the_rows():
    weight, rows = torch.randn(32, 9), torch.randn(700, 32)
    exact = pc._Exact(pc.Half.PAIRS, ((768, 896),), 1.25)
    out = torch.full((700, 9), float("nan"))
    exact.multiply(rows, weight, out)
    torch.testing.assert_close(out, rows @ weight)


def test_wants(monkeypatch):
    monkeypatch.setattr(pc, "MODE", pc.Mode.PAIRS)
    assert [n for n in (64, 877, 4092, 4096) if pc.wants(n)] == [4092, 4096]
    monkeypatch.setattr(pc, "MODE", pc.Mode.ALL)
    assert [n for n in (6, 64, 65, 877, 4092) if pc.wants(n)] == [65, 877, 4092]


class Mapping:
    """The page arithmetic of kv_pages._Mapping without a driver."""

    growth = kv_pages._Mapping.growth

    def __init__(self, page, size, mapped=0):
        self.page, self.size, self.mapped = page, size, mapped

    def grow(self, needed):
        while self.mapped < needed:
            self.mapped += min(self.page, self.size - self.mapped)

    def close(self):
        self.mapped = 0


@pytest.mark.parametrize("page, size", [(8, 144), (2, 34), (8, 142)])
def test_growth_is_what_grow_maps(page, size):
    for mapped in [*range(0, size, page), size]:
        for needed in range(size + 1):
            m = Mapping(page, size, mapped)
            said = m.growth(needed)
            m.grow(needed)
            assert said == m.mapped - mapped


def slots(mapped, full=178 * MIB, count=8):
    """X's packed KV: 178 MiB a full slot."""
    out = []
    for i in range(count):
        pages = object.__new__(kv_pages.SlotPages)
        table = NS(mapping=Mapping(2 * MIB, full, mapped[i] * MIB if i < len(mapped) else 0))
        table.needed = lambda end, full=full: min(full, end * full // 524288)
        table.grow = lambda end, t=table: t.mapping.grow(t.needed(end))
        pages.tables, pages.max_len = [table], 524288
        pages.end = pages.device = 0
        out.append(pages)
    return out


@pytest.fixture
def loan(monkeypatch):
    monkeypatch.setattr(pc, "MODE", pc.Mode.ALL)
    monkeypatch.setattr(pc, "ENABLED", True)

    def make(mapped):
        store = NS(loan_slots=tuple(slots(mapped)))
        kinds, size = pc.choose(14, 2, pc._unused(store))
        value = NS(owner=store, kinds=kinds, mapping=Mapping(size, size, size))
        monkeypatch.setattr(pc, "_loan", value)
        return store, size

    yield make


def total(store, size):
    return sum(t.mapping.mapped for s in store.loan_slots for t in s.tables) + size


def test_three_full_chats_keep_the_loan(loan):
    # 8 x 178 = 1,424 MiB; three full chats leave 890, the loan takes 868.
    store, size = loan([])
    for slot in store.loan_slots[:3]:
        slot.ensure(524288 - 512)
        assert pc.resident() == size == 868 * MIB
        assert total(store, size) <= 1424 * MIB


def test_a_fourth_full_chat_ends_it_before_mapping(loan):
    store, _ = loan([178, 178, 178])
    before = [t.mapping.mapped for s in store.loan_slots for t in s.tables]
    seen = []
    release = pc.release

    def watched():
        seen.append([t.mapping.mapped for s in store.loan_slots for t in s.tables])
        release()

    pc.release, keep = watched, release
    try:
        store.loan_slots[3].ensure(524288 - 512)
    finally:
        pc.release = keep
    assert seen == [before]  # released first, then mapped
    assert pc.resident() == 0


@pytest.mark.parametrize("mode", [pc.Mode.RESTORE, pc.Mode.PAIRS])
def test_older_modes_release_on_any_growth(loan, monkeypatch, mode):
    store, _ = loan([])
    monkeypatch.setattr(pc, "MODE", mode)
    store.loan_slots[0].ensure(4092)
    assert pc.resident() == 0


def test_every_growth_keeps_the_limit(loan):
    """Eight chats growing in turns: KV and loan never pass the KV's full size."""
    store, size = loan([])
    for tokens in range(8192, 524288 - 512, 40000):
        for slot in store.loan_slots:
            slot.ensure(tokens)
            assert total(store, pc.resident()) <= 1424 * MIB
    assert pc.resident() == 0


class FakeLoan:
    made: list[tuple[frozenset, int]] = []

    def __init__(self, store, size, kinds):
        self.owner, self.kinds, self.mapping = store, kinds, Mapping(size, size, size)
        FakeLoan.made.append((kinds, size))


def test_a_fourth_long_read_ends_in_few_steps(monkeypatch):
    """DECODE's case: one slot walks from empty to full beside three full ones.
    The loan shrinks kind by kind and is never borrowed again and again."""
    monkeypatch.setattr(pc, "MODE", pc.Mode.ALL)
    monkeypatch.setattr(pc, "ENABLED", True)
    monkeypatch.setattr(pc, "_Loan", FakeLoan)
    monkeypatch.setattr(pc, "_loan", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    FakeLoan.made = []
    store = NS(
        loan_slots=tuple(slots([178, 178, 178])),
        paged=True, _warm_slots=[], sources={2: 2, 8: 2},
    )
    for end in range(4092, 524288 - 512, 4092):
        for slot in (3, 4, 5, 6, 7):
            store.loan_slots[slot].ensure(end)
            pc.borrow(store, 14, 2)
            assert total(store, pc.resident()) <= 1424 * MIB
    sizes = [size for _, size in FakeLoan.made]
    assert sizes == sorted(set(sizes), reverse=True)  # each smaller than the last
    assert 1 <= len(sizes) <= 6 and pc.resident() == 0


def test_rows_above_the_row_split(monkeypatch):
    """4,093 to 4,096 rows: the stage edges (R4) are off, these weights on."""
    from vllm.models.deepseek_v41 import model

    monkeypatch.setattr(model, "_HC_ROWS", True)
    monkeypatch.setattr(model.envs, "VLLM_V41_MHC_PREFILL", "1", raising=False)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: 1)
    for rows in range(4090, 4097):
        assert (model._PrefillRows.for_stage(0, 14, rows) is not None) is (rows <= 4092)
        assert pc._JOINED.count(rows) == rows
