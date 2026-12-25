# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_SPLIT_QKV6: when the split projection is taken, and what reaches its library. No card."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41split_bind as split
from vllm.models.deepseek_v41 import dense_tm, model, six_rows

F16, U8, BOXES = torch.half, torch.uint8, (4096, 8192, 12288, 16384)


@pytest.fixture
def seen(monkeypatch):
    """The library's own entry, and a card that says it is sm_70 and records a graph."""
    calls = []

    def entry(rank, box, places, stream):
        calls.append((rank, [box[i] for i in range(4)], [places[i] for i in range(8)]))
        return 0

    monkeypatch.setattr(split, "_library", lambda: SimpleNamespace(slim_split6=entry))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(six_rows, "_boxes", (BOXES, 2))
    return calls


def layer(role="qkv", dense6=True, eps=1e-20):
    """What _window_projection reads of an attention layer; its own launches answer "served"."""
    runner = SimpleNamespace(
        role=role, dense6=dense6, widths=[1280, 512],
        codes=[torch.zeros(w * 5120, dtype=U8) for w in (1280, 512)], scale=[torch.zeros(w * 640, dtype=U8) for w in (1280, 512)],
    )  # fmt: skip
    return SimpleNamespace(wq_a=SimpleNamespace(v41_small_m=runner), q_norm=model.V41Norm(1280, eps))


def projected(monkeypatch, attn, x, on=True):
    monkeypatch.setenv("VLLM_V41_SPLIT_QKV6", "1" if on else "0")
    monkeypatch.setattr(dense_tm, "fused", lambda first, x: ("query", "key"))
    monkeypatch.setattr(model.V41Norm, "forward", lambda self, x: f"normed {x}")
    return model.V41Attention._window_projection(attn, x)


def test_every_buffer_reaches_the_library_in_its_place(monkeypatch, seen):
    attn, x = layer(), torch.zeros(6, 5120, dtype=F16)
    query, key = projected(monkeypatch, attn, x)
    ((rank, boxes, places),) = seen
    r = attn.wq_a.v41_small_m
    assert (rank, boxes) == (2, list(BOXES))
    assert places == [t.data_ptr() for t in (x, r.codes[0], r.scale[0], r.codes[1], r.scale[1], attn.q_norm.weight, query, key)]
    assert (query.shape, key.shape, query.dtype, key.dtype) == ((6, 1280), (6, 512), F16, F16)


@pytest.mark.parametrize("on, rows, capturing", [(False, 6, True), (True, 5, True), (True, 6, False), (True, 4092, True)])
def test_the_others_keep_their_launches(monkeypatch, seen, on, rows, capturing):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    assert projected(monkeypatch, layer(), torch.zeros(rows, 5120, dtype=F16), on) == ("normed query", "key")
    assert not seen


@pytest.mark.parametrize("attn", [layer(role="extra"), layer(dense6=False)])
def test_other_weights_stop(monkeypatch, seen, attn):
    with pytest.raises(RuntimeError, match="four chains"):
        projected(monkeypatch, attn, torch.zeros(6, 5120, dtype=F16))


def test_without_mailboxes_it_stops(monkeypatch, seen):
    monkeypatch.setattr(six_rows, "_boxes", None)
    with pytest.raises(RuntimeError, match="after prepare"):
        projected(monkeypatch, layer(), torch.zeros(6, 5120, dtype=F16))


def test_another_norm_stops(monkeypatch, seen):
    with pytest.raises(ValueError, match="eps"):
        projected(monkeypatch, layer(eps=1e-6), torch.zeros(6, 5120, dtype=F16))
    assert not seen


def test_an_error_of_the_launch_stops(monkeypatch, seen):
    monkeypatch.setattr(split, "_library", lambda: SimpleNamespace(slim_split6=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        projected(monkeypatch, layer(), torch.zeros(6, 5120, dtype=F16))


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41split.so").write_bytes(b"not what was built")
    (tmp_path / "v41split.sha256").write_text("0" * 64)
    monkeypatch.setattr(split, "__file__", str(tmp_path / "v41split_bind.py"))
    split._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        split._library()


def test_the_mailbox_is_as_large_as_its_library_says(monkeypatch):
    lib = SimpleNamespace(slim_split6=lambda: 0, slim_split_open=lambda: 0, slim_split_bytes=lambda: split.BYTES + 16)
    monkeypatch.setattr(split.ct, "CDLL", lambda path: lib)
    with pytest.raises(RuntimeError, match="mailbox"):
        split.load("v41split.so")
