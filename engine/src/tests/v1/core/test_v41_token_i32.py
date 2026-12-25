# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TOKEN_I32 (vllm/v1/token_i32.py): every result must equal what the lists give. The expected values come from the
list path itself (the hasher over the whole prompt, Python's own list compare), never from the new code."""

import pickle
import random

import numpy as np
import pytest

from vllm import envs
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.v41_multi_seq import _session_tokens_match, _tokens_of, common_prefix
from vllm.v1.core.sched.v41_store import tokens_bytes
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.token_i32 import ChainCache, TokenIds, TokenRow, as_i32, common_len, wire

BLOCK = 16
init_none_hash(sha256)
HASHER = get_request_block_hasher(BLOCK, sha256)


def ids_of(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(129280) for _ in range(n)]


def core_request(ids, salt=None):
    return EngineCoreRequest(
        request_id="r", prompt_token_ids=ids, mm_features=None, sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None, arrival_time=0.0, lora_request=None, cache_salt=salt, data_parallel_rank=None,
    )


def switch(monkeypatch, on: bool) -> None:
    monkeypatch.setenv("VLLM_V41_TOKEN_I32", "1" if on else "0")
    envs.disable_envs_cache() if hasattr(envs, "disable_envs_cache") else None
    assert envs.VLLM_V41_TOKEN_I32 is on


def by_lists(monkeypatch, ids, salt=None) -> Request:
    switch(monkeypatch, False)
    return Request.from_engine_core_request(core_request(list(ids), salt), HASHER)


def through_core(monkeypatch, chains, ids, salt=None) -> Request:
    """The request as EngineCore.preprocess_add_request builds it, over the real wire format."""
    from vllm.v1.engine.core import EngineCore

    switch(monkeypatch, True)
    frames = MsgpackEncoder().encode(wire(core_request(list(ids), salt)))
    got = MsgpackDecoder(EngineCoreRequest).decode([bytes(f) for f in frames])
    assert got.prompt_token_ids is None and got.prompt_i32.dtype == np.int32
    core = EngineCore.__new__(EngineCore)
    core.mm_receiver_cache, core._v41_chains, core.request_block_hasher = None, chains, HASHER
    return core.preprocess_add_request(got)[0]


def check_equal(new: Request, old: Request) -> None:
    assert new.block_hashes == old.block_hashes
    assert new.prompt_token_ids == old.prompt_token_ids and type(new.prompt_token_ids) is list
    assert new._all_token_ids == old._all_token_ids
    assert new.token_row.view().tolist() == old._all_token_ids
    assert old.token_row is None


def test_a_chat_that_grows_branches_shrinks_and_changes_salt(monkeypatch):
    chains = ChainCache(BLOCK, chains=3)
    base = ids_of(1, 5003)
    edited = [*base[:2500], (base[2500] + 1) % 129280, *base[2501:]]
    prompts = [
        (base, None), (base + ids_of(2, 877), None), (base + ids_of(3, 5), None), (base[:4000], None), (base[:15], None),
        (base, "other"), (base + ids_of(2, 877), "other"), (edited, None), (ids_of(9, 40), None), (base[:1], None),
        (base + ids_of(2, 877) + ids_of(4, 900), None), (base, None),
    ]
    for ids, salt in prompts:
        new = through_core(monkeypatch, chains, ids, salt)
        check_equal(new, by_lists(monkeypatch, ids, salt))
        switch(monkeypatch, True)
        answer = ids_of(len(ids), 700)
        new.append_output_token_ids(answer[0]); new.append_output_token_ids(answer[1:])
        old = by_lists(monkeypatch, ids, salt)
        old.append_output_token_ids(answer[0]); old.append_output_token_ids(answer[1:])
        check_equal(new, old)
        assert len(chains._chains) <= 3


def test_the_hashes_are_taken_over_not_computed_again(monkeypatch):
    """Shown to fail: with the chain forgotten, the hasher would run over every block."""
    chains = ChainCache(BLOCK)
    ran = []
    from vllm.v1.core import kv_cache_utils as u
    real = u.hash_block_tokens
    monkeypatch.setattr(u, "hash_block_tokens", lambda *a: ran.append(1) or real(*a))
    base = ids_of(5, 16 * 500)
    through_core(monkeypatch, chains, base)
    assert len(ran) == 500
    ran.clear()
    through_core(monkeypatch, chains, base + ids_of(6, 160))
    assert len(ran) == 10


def test_requests_with_extra_keys_take_nothing_over(monkeypatch):
    class R:
        mm_features, prompt_embeds, lora_request = None, None, None
    assert ChainCache.plain(R)
    for field in ("mm_features", "prompt_embeds", "lora_request"):
        r = type("X", (R,), {field: [1]})
        assert not ChainCache.plain(r)
    chains = ChainCache(BLOCK)
    through_core(monkeypatch, chains, ids_of(1, 64))
    adopted, key = chains.adopt(np.array(ids_of(1, 64), dtype=np.int32), None, plain=False)
    assert adopted.hashes == [] and key is None


@pytest.mark.parametrize("n,m,at", [(0, 5, 0), (5, 5, 5), (5, 9, 5), (9, 5, 3), (4096, 5000, 4095), (1, 1, 0), (1, 1, 1)])
def test_common_prefix_is_the_lists_one(n, m, at):
    a, b = ids_of(1, max(n, m)), ids_of(1, max(n, m))
    if at < min(n, m):
        b[at] = (b[at] + 1) % 129280
    a, b = a[:n], b[:m]
    want = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(n, m))
    assert want == at
    assert common_len(as_i32(a), as_i32(b)) == common_prefix(as_i32(a), as_i32(b)) == common_prefix(a, b) == at


def test_a_view_does_not_change_when_the_row_grows_and_cannot_be_written():
    row = TokenRow(np.arange(10, dtype=np.int32))
    early = row.view()
    for k in range(3):
        row.extend(list(range(5000 * k, 5000 * (k + 1))))
    assert early.tolist() == list(range(10)) and len(row) == 15010
    assert row.view(12).tolist() == [*range(10), 0, 1] and row.view().tolist()[10:] == list(range(15000))
    with pytest.raises(ValueError):
        early[0] = 5
    with pytest.raises(IndexError):
        row.view(15011)


def test_slot_and_store_readers(monkeypatch):
    ids = ids_of(4, 3000)
    new, old = through_core(monkeypatch, ChainCache(BLOCK), ids), by_lists(monkeypatch, ids)
    for end in (None, 0, 1, 2999, 3000):
        assert list(_tokens_of(new, end)) == list(_tokens_of(old, end))
        assert tokens_bytes(_tokens_of(new, end)) == tokens_bytes(_tokens_of(old, end))
    other = [*ids[:2000], 7, *ids[2001:]]
    for hit in (0, 1999, 2000, 2001, 3000):
        want = ids[:hit] == other[:hit]
        assert _session_tokens_match(new, as_i32(other), hit) is want
        assert _session_tokens_match(old, other, hit) is want


def test_the_message_to_the_workers(monkeypatch):
    ids = ids_of(8, 2000)
    new, old = through_core(monkeypatch, ChainCache(BLOCK), ids), by_lists(monkeypatch, ids)
    a = NewRequestData.from_request(new, ([1],), new._all_token_ids)
    b = NewRequestData.from_request(old, ([1],), old._all_token_ids)
    blob = pickle.dumps(a, protocol=5)
    assert len(blob) < 4 * 2000 + 2000  # one copy of the ids, not two
    a = pickle.loads(blob)
    assert a.prompt_token_ids.tolist() == b.prompt_token_ids and a.prefill_token_ids.tolist() == b.prefill_token_ids
    switch(monkeypatch, True)
    new.append_output_token_ids([5, 6]); old.append_output_token_ids([5, 6])
    a = NewRequestData.from_request(new, ([1],), new._all_token_ids)
    assert a.prompt_token_ids.tolist() == ids and a.prefill_token_ids.tolist() == [*ids, 5, 6]


def test_token_ids_refuse_an_array_that_no_longer_fits():
    ids = TokenIds([1, 2, 3], np.array([1, 2, 3], dtype=np.int32))
    assert ids == [1, 2, 3] and as_i32(ids) is ids.i32
    ids.append(4)
    with pytest.raises(RuntimeError):
        as_i32(ids)
    with pytest.raises(ValueError):
        TokenIds([1, 2], np.array([1], dtype=np.int32))
    joined = TokenIds.join((1, 2, 3, 4), np.array([1, 2, 3, 4], dtype=np.int32), 3, [9, 8])
    assert joined == [1, 2, 3, 9, 8] and joined.i32.tolist() == [1, 2, 3, 9, 8]
