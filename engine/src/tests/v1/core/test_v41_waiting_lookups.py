# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lookups of a chat that waits, through the real KVCacheManager, block pool and slot table. Only the store's answer is
a stand-in: it says which entry it has.

Every chat here is counted in blocks of 16 tokens. Chat A: a prompt of 340 tokens (its snapshot ends there), then its
answer. The start a later chat gets is arithmetic: the last whole block at or before the snapshot's end, 336 = 21 * 16."""

from types import SimpleNamespace

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_manager as kcm
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.v41_multi_seq import V41SlotTable
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, SlidingWindowMLASpec
from vllm.v1.request import Request

BLOCK, PROMPT = 16, 340
WORDS = list(range(1, PROMPT + 1))


class Store:
    """What V41SlotTable asks of the store; ``has``: the entry its next lookup finds."""

    dump = None
    index = SimpleNamespace(set_base=lambda *a: None, base_after_hit=lambda *a: None)

    def __init__(self):
        self.has = None

    def release(self, holder):
        pass

    def lookup(self, *a):
        return ("hit", self.has) if self.has else (None, None)

    def save(self, *a):
        return None, None


def chat(name, words):
    return Request(
        request_id=name, prompt_token_ids=list(words), sampling_params=SamplingParams(max_tokens=9),
        pooling_params=None, block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(kcm, "_V41_SESSION_PREFIX", True)
    init_none_hash(sha256)

    def make(eagle, store=None):
        spec = SlidingWindowMLASpec(
            block_size=BLOCK, num_kv_heads=1, head_size=512, dtype=torch.float16, alignment=BLOCK * 1024, sliding_window=134
        )
        manager = kcm.KVCacheManager(
            KVCacheConfig(num_blocks=400, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["l"], spec)]),
            max_model_len=8192, max_in_flight_tokens=8192, enable_caching=True, use_eagle=eagle, log_stats=False,
            hash_block_size=BLOCK,
        )
        table = V41SlotTable(2, 64, True, snapshot_hits=True, store=store)
        manager.v41_multi_seq_slots = table
        return manager, table

    return make


def runs_and_ends(manager, table, answer):
    """Chat A: its prompt in one step, then ``answer`` tokens. More than 64 of them and only its snapshot can be used."""
    a = chat("A", WORDS)
    manager.get_computed_blocks(a)
    table.assign(a)
    for rows in (PROMPT, answer):
        assert manager.allocate_slots(a, rows) is not None
        table.forward("A", rows)
        a.num_computed_tokens += rows
        if rows == PROMPT:
            for k in range(answer):
                a.append_output_token_ids(100_000 + k)
    table.release(a)
    manager.free(a)
    return list(a.all_token_ids)


@pytest.mark.parametrize("more", [1, 5, 11, 12, 28])
def test_a_prompt_that_ends_soon_after_a_snapshot(engine, more):
    """The first prompt again and 1 to 11 words (less than one more block): stopped the engine with an IndexError. Only
    without use_eagle: with it (DSpark, as this model is served) a hit is a block shorter and the block after it exists."""
    manager, table = engine(eagle=False)
    runs_and_ends(manager, table, 200)
    b = chat("B", WORDS + [7] * more)
    blocks, start = manager.get_computed_blocks(b)
    assert start == 336 and table.snap_matched == {"B": 0}
    b.num_computed_tokens = start
    assert table.assign(b) == 0


@pytest.mark.parametrize("answer, words", [(40, 380), (200, 340)], ids=["session", "snapshot"])
def test_the_pool_forgets_a_waiting_chat_and_the_store_has_it(engine, answer, words):
    """Looked up while the pool had its beginning, not admitted, looked up again when only the store has it: stopped the
    engine at admission with "admitted at 320 with a store hit at 320 (session slot 0)"."""
    store = Store()
    manager, table = engine(True, store)
    b = chat("B", runs_and_ends(manager, table, answer)[:words] + [7] * 40)
    _, first = manager.get_computed_blocks(b)
    assert first > 0 and table.matched == {"B": 0}
    assert manager.reset_prefix_cache()
    store.has = SimpleNamespace(at=320, entry=1, ring_lo=0, prompt_end=PROMPT)
    _, second = manager.get_computed_blocks(b)
    assert second == 0 and b.v41_store_hit == "hit"
    b.num_computed_tokens = 320
    assert table.assign(b) in (0, 1) and table.by_req.keys() == {"B"}


def test_a_lookup_that_finds_nothing_leaves_nothing_behind(engine):
    """The same with the store empty: a cold read. Its session, ended while its prompt is still read, is one that can be
    continued like any other; with the first lookup's snapshot still noted it was thrown away."""
    manager, table = engine(True, Store())
    b = chat("B", runs_and_ends(manager, table, 200)[:PROMPT] + [7] * 40)
    manager.get_computed_blocks(b)
    assert table.snap_matched == {"B": 0} and manager.reset_prefix_cache()
    _, start = manager.get_computed_blocks(b)
    assert start == 0 and not table.matched and not table.snap_matched
    slot = table.assign(b)
    assert manager.allocate_slots(b, 160) is not None
    table.forward("B", 160)
    b.num_computed_tokens = 160
    table.release(b)
    assert table.records[slot] == (list(b.all_token_ids), 160)


def test_a_waiting_chat_that_is_ended_leaves_nothing_behind(engine):
    manager, table = engine(True, Store())
    b = chat("B", runs_and_ends(manager, table, 200)[:PROMPT] + [7] * 40)
    manager.get_computed_blocks(b)
    assert table.snap_matched == {"B": 0}
    table.release(b)
    assert not table.matched and not table.snap_matched
