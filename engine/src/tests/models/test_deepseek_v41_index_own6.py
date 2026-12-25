# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_INDEX_OWN6: what the index search of six rows is given, and where its mailbox lies. The engine's own search
call and store bank; the library's entries are stand-ins. No card."""

import ctypes
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm import distributed
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.model_executor.kernels import v41index_bind
from vllm.model_executor.layers.quantization import gguf_shared_prefill
from vllm.models.deepseek_v41 import attention_ops, index_tiled, kv_store

RANK, STORE, KEYS, MAIL = 2, 5000, 3000, 77777


@pytest.fixture
def library(monkeypatch):
    calls = []

    def search(rank, box, at, width, places, ratio, small, steps, stream):
        calls.append(("search", rank, [box[i] for i in range(4)], [at[i] for i in range(7)], width, places, ratio, small, steps))
        ctypes.memset(at[6], 7, 6 * 512 * 4)
        return 0

    def empty(box, width):
        calls.append(("open", box, width))
        ctypes.memset(box, 0xFF, MAIL)
        return 0

    stand = SimpleNamespace(slim_index=search, slim_index_open=empty, slim_index_bytes=lambda width: MAIL)
    monkeypatch.setattr(v41index_bind, "_library", lambda: stand)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a: None)
    return calls


@pytest.fixture
def make_bank(library, monkeypatch):
    """The store's bank on ordinary memory; the four cards' pieces lie one behind the other. Three stages unless told."""
    monkeypatch.setenv("VLLM_V41_SCORE_PUSH6", "1")
    monkeypatch.setenv("VLLM_V41_INDEX_OWN6", "1")
    memory, asked = [], []

    def shared(size, group):
        asked.append(size)
        step = (size + 4095) // 4096 * 4096
        memory.append(torch.full((4 * step + 4096,), 99, dtype=torch.uint8))
        start = (memory[0].data_ptr() + 4095) // 4096 * 4096
        return [start + i * step for i in range(4)]

    def view(pointer, shape, kind):
        at = pointer - memory[0].data_ptr()
        return memory[0][at : at + shape[0]]

    monkeypatch.setattr(CustomAllreduce, "create_shared_buffer", staticmethod(shared))
    monkeypatch.setattr(gguf_shared_prefill, "_DeviceView", view)
    barrier = []
    group = SimpleNamespace(rank_in_group=RANK, world_size=4, cpu_group=None, barrier=lambda: barrier.append(len(library)))

    def make(stages=3):
        monkeypatch.setattr(distributed, "get_pp_group", lambda: SimpleNamespace(world_size=stages))
        made = kv_store.V41IndexBank(STORE, "cpu", group)
        assert barrier == [1]  # its own mailbox is empty before any card may write
        (made.asked,) = asked  # one shared buffer a card, of this many bytes
        return made

    make.asked = asked
    return make


@pytest.fixture
def bank(make_bank):
    return make_bank()


def test_where_two_workers_share_a_card_it_needs_one_split(make_bank, library, monkeypatch):
    monkeypatch.setenv("VLLM_V41_PP_DIAGNOSTIC_LAYOUT", "1")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,14,8,4")
    monkeypatch.setenv("VLLM_V41_ONE_SPLIT", "0")
    with pytest.raises(ValueError, match="INDEX_OWN6 needs VLLM_V41_ONE_SPLIT=1"):
        make_bank(5)
    assert not make_bank.asked and not library  # before any memory or launch
    monkeypatch.setenv("VLLM_V41_ONE_SPLIT", "1")
    assert make_bank(5).own6 is not None


def six_rows():
    return dict(
        q=torch.randn(6, 8, 128).half(), weights=torch.randn(6, 8).half(), keys=torch.zeros(KEYS, 68, dtype=torch.uint8),
        positions=torch.arange(5994, 6000, dtype=torch.int32), valid_tokens=torch.tensor([True] * 5 + [False]), ratio=2,
    )  # fmt: skip


def test_the_mailbox_lies_behind_everything_else_of_the_bank(bank, library):
    (what, box, width), = library
    result_end = bank.result6.data_ptr() + bank.result6.numel() * 2
    assert (what, width) == ("open", bank.width) and bank.width == STORE and box == bank.own6[RANK]
    assert box % 16 == 0 and result_end <= box < result_end + 16
    assert box + MAIL == bank.pointers[RANK] + bank.asked
    assert [b - p for b, p in zip(bank.own6, bank.pointers)] == [box - bank.pointers[RANK]] * 4
    assert box - (bank.own.data_ptr() + bank.own.numel()) in range(16)
    assert bool((bank.own == 0).all())  # what the other searches use stays as it was
    assert bank.result6.shape == (6, STORE)


def test_the_served_exchange_gets_the_bank_it_had_before(bank, monkeypatch):
    """score_push6 asks for exactly flags, eight rows and six results. With the mailbox behind them it refused the bank
    ("v41decode needs contiguous Byte [14681312]", 1,024 + 28 * 524,296)."""
    assert [1024 + 28 * w for w in (524296, 262152)] == [14681312, 7341280]  # what its refusals named on two boards
    given = []
    ops = SimpleNamespace(score_push6=lambda own, *rest: given.append((own, rest)))
    monkeypatch.setattr(torch.ops, "v41decode", ops, raising=False)
    monkeypatch.setattr(index_tiled, "_tc_counters", lambda out, heads: None)
    now = six_rows()
    out = index_tiled.push6(bank, now["q"], now["weights"], now["keys"], now["positions"], 2)
    ((own, rest),) = given
    assert own.shape == (1024 + 28 * STORE,) and own.is_contiguous() and own.data_ptr() % 16 == 0
    assert own.data_ptr() == bank.pointers[RANK] and rest[:5] == (*bank.pointers, RANK)
    assert out.shape == (6, KEYS) and out.data_ptr() == own.data_ptr() + 1024 + 16 * STORE


@pytest.fixture
def switched(monkeypatch):
    monkeypatch.setattr(attention_ops, "_SCORE_PUSH6", True)
    monkeypatch.setattr(attention_ops, "_INDEX_OWN6", True)
    monkeypatch.setattr(attention_ops, "index_tiled", index_tiled, raising=False)  # SCORE_PUSH6 needs INDEX_TILED, which imports it
    monkeypatch.setitem(attention_ops._CUDA_INDEX, "ok", True)
    counters = torch.zeros(4, dtype=torch.int64)
    monkeypatch.setattr(index_tiled, "_tc_counters", lambda out, heads: counters)
    return counters


def never(*a, **k):
    raise AssertionError("a served launch ran as well")


def test_six_rows_go_to_the_one_search(bank, library, switched, monkeypatch):
    monkeypatch.setattr(index_tiled, "push6", never)
    given = six_rows()
    out = attention_ops.select_packed_positions(all_reduce=never, bank=bank, **given)
    _, rank, boxes, at, width, places, ratio, small, steps = library[-1]
    assert (rank, boxes, width, places, ratio, small, steps) == (RANK, list(bank.own6), STORE, KEYS, 2, 81920, 15)
    assert at[2] == given["keys"].data_ptr() and at[4] == given["valid_tokens"].data_ptr() and at[5] == switched.data_ptr()
    assert at[6] == out.data_ptr() and out.shape == (6, 512) and out.dtype == torch.int32 and int(out[5, 511]) == 0x07070707


@pytest.mark.parametrize("change", ["switch off", "five rows", "no bank", "fewer places"])
def test_everything_else_keeps_its_launches(change, bank, library, switched, monkeypatch):
    given, top_k = six_rows(), 512
    if change == "switch off":
        monkeypatch.setattr(attention_ops, "_INDEX_OWN6", False)
    elif change == "five rows":
        given |= {k: given[k][:5] for k in ("q", "weights", "positions", "valid_tokens")}
    elif change == "fewer places":
        top_k = 256
    before, reached = len(library), []

    def served(*a, **k):
        reached.append(a)
        raise StopIteration

    for name in ("push6", "scores"):
        monkeypatch.setattr(index_tiled, name, served)
    monkeypatch.setattr(attention_ops, "_INDEX_TILED", True)
    with pytest.raises(StopIteration):
        attention_ops.select_packed_positions(all_reduce=never, bank=None if change == "no bank" else bank, top_k=top_k, **given)
    assert len(reached) == 1 and len(library) == before


def test_a_store_without_a_mailbox_stops(library, switched):
    bank = SimpleNamespace(partial=torch.zeros(8, STORE), width=STORE, own6=None)
    with pytest.raises(RuntimeError, match="no mailbox"):
        attention_ops.select_packed_positions(all_reduce=never, bank=bank, **six_rows())


@pytest.mark.parametrize("wrong", [dict(places=STORE + 1), dict(ratio=3), dict(rank=4), dict(rows=5)])
def test_the_binding_refuses_what_the_launch_cannot_take(wrong, library):
    given = six_rows()
    rows = wrong.get("rows", 6)
    keys = torch.zeros(wrong.get("places", KEYS), 68, dtype=torch.uint8)
    with pytest.raises(ValueError, match="v41index"):
        v41index_bind.search6(
            (4096, 8192, 12288, 16384), wrong.get("rank", 0), STORE, given["q"].reshape(48, 128), given["weights"].reshape(48), keys,
            given["positions"][:rows].long(), given["valid_tokens"], wrong.get("ratio", 2), torch.zeros(4, dtype=torch.int64),
            torch.zeros(6, 512, dtype=torch.int32),
        )  # fmt: skip
    assert not library
