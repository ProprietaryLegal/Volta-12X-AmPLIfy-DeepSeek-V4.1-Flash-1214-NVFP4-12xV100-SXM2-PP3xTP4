# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_FFN_SUM's path through V41MoE, with stand-ins for the card's part.
The kernels themselves: prefill/kern/layer_board.py on a V100."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41_layer_sums
from vllm.models.deepseek_v41 import model


def _chunk(rows, **other):
    given = dict(ndim=2, shape=torch.Size((rows, 5120)), is_cuda=True, dtype=torch.float16, is_contiguous=lambda: True)
    return SimpleNamespace(**{**given, **other})


def _world(monkeypatch, size=4, largest=8 << 20):
    small = SimpleNamespace(should_custom_ar=lambda x: x.shape[0] * x.shape[1] * 2 < largest)
    group = SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=small))
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: size)


@pytest.mark.parametrize("rows,takes", ((6, False), (819, False), (820, True), (877, True), (1024, True), (4092, True), (4097, False)))
def test_only_chunks_nccl_adds(rows, takes, monkeypatch):
    _world(monkeypatch)  # the engine's own sum ends at 8 MiB: 819 rows
    assert model._sums_through_nccl(_chunk(rows)) is takes


@pytest.mark.parametrize("other", (dict(is_cuda=False), dict(dtype=torch.float32), dict(is_contiguous=lambda: False)))
def test_other_inputs_keep_the_runner(other, monkeypatch):
    _world(monkeypatch)
    assert model._sums_through_nccl(_chunk(4092, **other)) is False


def test_two_cards_keep_the_runner(monkeypatch):
    _world(monkeypatch, size=2)
    assert model._sums_through_nccl(_chunk(4092)) is False


@pytest.mark.parametrize("on,top_k,own", ((True, 6, True), (False, 6, False), (True, 3, False)))
def test_the_prompt_path_and_its_order(on, top_k, own, monkeypatch):
    order = []
    monkeypatch.setattr(model, "_FFN_SUM", on)
    monkeypatch.setattr(model, "_sums_through_nccl", lambda x: True)
    monkeypatch.setattr(model, "tensor_model_parallel_all_reduce", lambda x: order.append("sum") or x + 100)

    class Native:
        def forward_prefill(self, x, ids, weights, shared):
            order.append("routed")
            assert ids.dtype == torch.int32 and weights.dtype == torch.float32
            return shared + x + ids[:, :1] * weights[:, :1]

    class Experts:
        def __init__(self):
            self.top_k, self.quant_method = top_k, SimpleNamespace(native_moe=Native())

        def __call__(self, hidden_states, router_logits):
            order.append("runner")
            return hidden_states

    def route(x, logits, k, renormalize):
        order.append("route")
        assert k == 6 and renormalize
        return torch.full((len(x), k), 0.5), torch.full((len(x), k), 2)

    moe = SimpleNamespace(
        gate=lambda x: order.append("gate") or x, experts=Experts(), _route=route,
        shared_experts=lambda x: order.append("shared") or x * 10,
    )
    moe._prompt = lambda x: model.V41MoE._prompt(moe, x)
    x = torch.ones(3, 4)
    out = model.V41MoE.forward(moe, x)
    if own:
        assert order == ["gate", "shared", "route", "routed", "sum"]
        assert torch.equal(out, torch.full((3, 4), 112.0))
    else:
        assert order == ["gate", "runner"]


def test_shapes_are_checked_before_the_library():
    good = torch.zeros(12, 5120, dtype=torch.float16)
    with pytest.raises(ValueError, match="weights"):
        v41_layer_sums._need("weights", torch.zeros(2, 6).half(), (2, 6), torch.float32)
    with pytest.raises(ValueError, match="down"):
        v41_layer_sums._need("down", good.T, (12, 5120), torch.float16)
    assert v41_layer_sums._need("down", good, (12, 5120), torch.float16) == good.data_ptr()
