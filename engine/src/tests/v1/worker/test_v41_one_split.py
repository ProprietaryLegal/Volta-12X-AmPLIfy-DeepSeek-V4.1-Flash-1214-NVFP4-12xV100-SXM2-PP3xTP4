# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ONE_SPLIT without a card: who asks, in which order, and what stops a worker. The driver is a stand-in;
that the real one honours the call for every launch is a test on cards."""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.models.deepseek_v41 import contract
from vllm.v1.worker.gpu import v41_one_split as split


class Driver:
    def __init__(self, calls, set_rc=0, get_rc=0, answer=1):
        self.calls, self.set_rc, self.get_rc, self.answer = calls, set_rc, get_rc, answer

    def cuCtxSetCacheConfig(self, wish):
        self.calls.append(("set", wish))
        return self.set_rc

    def cuCtxGetCacheConfig(self, out):
        self.calls.append(("get",))
        out._obj.value = self.answer
        return self.get_rc


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("context", device.index)))
    return calls


def test_context_first_then_the_wish_then_read_back(calls):
    split.prefer_shared(torch.device("cuda:3"), Driver(calls))
    assert calls == [("context", 3), ("set", 1), ("get",)]  # 1: CU_FUNC_CACHE_PREFER_SHARED in cuda.h


@pytest.mark.parametrize("bad", [{"set_rc": 201}, {"get_rc": 201}, {"answer": 0}])
def test_a_refusal_stops_the_worker(calls, bad):
    with pytest.raises(RuntimeError, match="VLLM_V41_ONE_SPLIT"):
        split.prefer_shared(torch.device("cuda:0"), Driver(calls, **bad))


def parallel(stages, dp=1):
    return SimpleNamespace(pipeline_parallel_size=stages, tensor_parallel_size=4, data_parallel_size=dp)


def test_only_workers_that_share_a_card_ask(monkeypatch):
    monkeypatch.setenv(contract.DIAGNOSTIC_KNOB, "1")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,14,8,4")
    asked = []
    monkeypatch.setattr(split, "prefer_shared", lambda device: asked.append(device))
    for rank in range(20):
        split.one_split(rank, rank, parallel(5))
    # Stage 2 (layers 14 to 27) has its board alone: ranks 8 to 11.
    assert asked == [*range(8), *range(12, 20)]


def test_refused_where_no_card_is_shared():
    for layout in (parallel(3), parallel(5, dp=2)):
        with pytest.raises(ValueError, match="share cards"):
            split.one_split(torch.device("cuda:0"), 0, layout)


def test_off_by_default_and_outside_the_compiled_model(monkeypatch):
    monkeypatch.delenv("VLLM_V41_ONE_SPLIT", raising=False)
    assert envs.VLLM_V41_ONE_SPLIT is False
    monkeypatch.setenv("VLLM_V41_ONE_SPLIT", "1")
    assert envs.VLLM_V41_ONE_SPLIT is True
    assert "VLLM_V41_ONE_SPLIT" not in envs.compile_factors()
