# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MAX_COUPLING through a real round of V41DSparkSpeculator: propose, _select_drafts, the drafter's coupled path, then
try_sample_target. The library's two entries are stand-ins that keep what they were given (coupling.cu itself is tested by
test_coupling.py beside it, on CPU and on cards). No card."""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels import v41emc_bind as emc
from vllm.models.deepseek_v41 import dspark as dspark_model
from vllm.models.deepseek_v41 import max_coupling, multi_rows
from vllm.models.deepseek_v41.dspark import DSparkDeepseekV41ForCausalLM
from vllm.models.deepseek_v41.max_coupling import MaxCoupling
from vllm.v1.spec_decode import coupled_draw
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark import v41
from vllm.v1.worker.gpu.spec_decode.dspark.v41 import V41DSparkSpeculator

SLOTS, SLOT, COUNT, VOCAB, START = 4, 2, 100, 400, 100
GUESSES = [7, 11, 13, 17, 19]


def read(address, n, kind):
    return list((kind * n).from_address(address))


class Library:
    def __init__(self):
        self.seen = []

    def emc_open(self, box):
        self.seen.append(("open", box))
        return 0

    def emc_draw(self, a, stream):
        self.seen.append(("draw", a.rank, a.start, a.count, read(a.slot, 1, ctypes.c_int32)[0], read(a.key, 1, ctypes.c_int64)[0],
                          read(a.positions, 5, ctypes.c_int64), read(a.temperature, 1, ctypes.c_float)[0], read(a.anchor, 1, ctypes.c_int64)[0], a.scale, a.dead))
        (ctypes.c_int64 * 5).from_address(a.tokens)[:] = GUESSES
        return 0

    def emc_check(self, a, stream):
        self.seen.append(("check", a.rows, a.width, a.slot, read(a.key, 1, ctypes.c_int64)[0], read(a.positions, a.rows, ctypes.c_int64),
                          read(a.drafts, a.rows, ctypes.c_int32), read(a.temperature, 1, ctypes.c_float)[0], a.score, a.drawn))
        (ctypes.c_int64 * a.width).from_address(a.tokens)[:] = [7, 11, 99, 0, 0, 0]
        ctypes.c_int32.from_address(a.kept).value = 3
        return 0


def aligned(*shape, dtype):
    t = torch.zeros(int(np.prod(shape)) + 64, dtype=dtype)
    skip = (-t.data_ptr() % 64) // t.element_size()
    return t[skip : skip + int(np.prod(shape))].view(*shape)


@pytest.fixture
def setting(monkeypatch):
    zeros, new = torch.zeros, lambda *a, **k: aligned(*(a[0] if isinstance(a[0], tuple) else a), dtype=k["dtype"]) if "pin_memory" not in k else zeros(*a, dtype=k["dtype"])
    monkeypatch.setattr(max_coupling, "torch", SimpleNamespace(**{**vars(torch), "zeros": new}))
    monkeypatch.setattr(coupled_draw, "ENABLED", True)
    monkeypatch.setattr(multi_rows, "ENABLED", False)
    monkeypatch.setattr(dspark_model, "_COUPLED_SHARD", True)
    monkeypatch.setattr(dspark_model, "_COUPLED_SHARD_CHECK", False)
    monkeypatch.setenv("VLLM_V41_ACCEPT_SHARD", "1")
    monkeypatch.setattr(DFlashSpeculator, "propose", lambda self, batch, *a, **k: (
        self._generate_draft(1, 5, {"draft": "metadata"}, None, None, cudagraph_runtime_mode=CUDAGraphMode.NONE), self.draft_tokens[:1])[1])


def speculator(on):
    calls = []
    d = DSparkDeepseekV41ForCausalLM.__new__(DSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(d)
    d.model = SimpleNamespace(norm=SimpleNamespace(weight=torch.zeros(8)))
    d.lm_head = SimpleNamespace(quant_method=SimpleNamespace(apply=lambda head, x, bias: aligned(5, COUNT, dtype=torch.float16)))
    d.greedy_graph, d.coupled_graph, d._markov_shard = None, None, object()

    class Picks:
        weight, embed = torch.zeros(COUNT, 256), torch.zeros(VOCAB, 256, dtype=torch.float16)
        table, code, row = aligned(VOCAB, 4, dtype=torch.float32), aligned(COUNT, 8, 4, dtype=torch.int32), aligned(COUNT, 4, dtype=torch.float32)
        start, rank, trust = START, 1, None
        head_input = staticmethod(lambda hidden, norm: hidden)

        def __call__(self, logits, anchor, *sampled):
            calls.append(("picks", len(sampled)))
            return torch.tensor(GUESSES)

    d._draft_tokens = Picks()
    library = Library()
    if on:
        d.max_coupling = MaxCoupling(d._draft_tokens, SLOTS, 1.0, [16, 32, 48, 64], library)
    s = V41DSparkSpeculator.__new__(V41DSparkSpeculator)
    s.draft_block, s.device, s.model, s.draft_logits, s._cut = 5, torch.device("cpu"), d, None, None
    s._round, s._paths_logged, s._shard_round, s._context_keep = None, set(), False, None
    s.draft_tokens, s.temperature = torch.zeros(SLOTS, 5, dtype=torch.int64), torch.zeros(SLOTS)
    s.sample_indices, s.sample_pos = torch.arange(5), torch.arange(301, 306)
    s.input_buffers = SimpleNamespace(input_ids=torch.tensor([42, 0, 0, 0, 0], dtype=torch.int32))
    s._run_model = lambda n, *a, **k: torch.zeros(n, 16)
    s._shard_accept = lambda *a: calls.append(("accept", float(a[1]))) or (torch.zeros(1, 6, dtype=torch.int64), torch.ones(1, dtype=torch.int32))
    s._shard_accept = type("Accept", (), {"count": COUNT, "__call__": staticmethod(s._shard_accept)})()
    s._model_state = SimpleNamespace(temperature_np=np.zeros(SLOTS, np.float32), keys_gpu=torch.arange(1000, 1000 + SLOTS), group_plan=None)
    return s, library, calls


def one_round(s, temperature, **states):
    s.temperature[SLOT] = temperature
    s._model_state.temperature_np[SLOT] = temperature
    idx = np.array([SLOT], dtype=np.int32)
    s.propose(SimpleNamespace(num_reqs=1, idx_mapping_np=idx, idx_mapping=torch.from_numpy(idx)))
    value = lambda np_, x: SimpleNamespace(np=np.full(SLOTS, x, np_), gpu=torch.full((SLOTS,), float(x)))  # noqa: E731
    sampling = SimpleNamespace(temperature=value(np.float32, temperature), top_k=value(np.int64, states.get("top_k", VOCAB)), top_p=value(np.float32, states.get("top_p", 1.0)),
                               min_p=value(np.float32, 0.0), vocab_size=VOCAB, max_num_logprobs=lambda i: states.get("logprobs", NO_LOGPROBS))
    off = np.zeros(SLOTS, bool)
    sampler = SimpleNamespace(compute_nans=False, sampling_states=sampling, logprob_token_ids_state=SimpleNamespace(max_num_token_ids=lambda i: 0),
                              logit_bias_state=SimpleNamespace(use_logit_bias=off), penalties_state=SimpleNamespace(use_penalty=off),
                              bad_words_state=SimpleNamespace(num_bad_words=SimpleNamespace(np=np.zeros(SLOTS, int))))
    batch = SimpleNamespace(num_reqs=1, num_tokens=6, num_draft_tokens=5, idx_mapping_np=idx, positions=torch.arange(300, 306), has_structured_output_reqs=False,
                            input_ids=torch.tensor([42, *s.draft_tokens[0].tolist()], dtype=torch.int32))
    model = SimpleNamespace(local_logits=lambda hidden, n: aligned(6, n, dtype=torch.float16))
    return s._accept_from_shards(model, SimpleNamespace(sampler=sampler, synthetic_conditional_rates=None, num_speculative_steps=5), torch.zeros(6, 16), batch,
                                 states.get("grammar"))


def test_a_sampled_round_draws_and_checks_with_the_same_slot_key_and_places(setting):
    s, library, calls = speculator(True)
    out = one_round(s, 0.5)
    opened, draw, check = library.seen
    assert opened == ("open", 32)  # rank 1 empties its own mailbox
    assert draw == ("draw", 1, START, COUNT, SLOT, 1000 + SLOT, [301, 302, 303, 304, 305], 0.5, 42, 1.0, 129279)
    c = s.model.max_coupling
    assert check == ("check", 6, 6, SLOT, 1000 + SLOT, [300, 301, 302, 303, 304, 305], [42, *GUESSES], 0.5, c.score.data_ptr(), c.drawn.data_ptr())
    assert out.sampled_token_ids.tolist() == [[7, 11, 99, 0, 0, 0]] and out.num_sampled.tolist() == [3]
    assert calls == [] and s.draft_tokens[0].tolist() == GUESSES


def test_a_greedy_round_never_comes_near_it(setting):
    s, library, calls = speculator(True)
    s.model.greedy_graph = lambda hidden, anchor: torch.tensor(GUESSES)
    one_round(s, 0.0)
    assert [x[0] for x in library.seen] == ["open"] and calls == [("accept", 0.0)]


@pytest.mark.parametrize("states", [{"top_p": 0.9}, {"top_k": 40}, {"logprobs": 3}, {"grammar": object()}], ids=lambda s: next(iter(s)))
def test_steps_with_more_than_a_temperature_go_the_old_way(setting, states):
    s, library, calls = speculator(True)
    assert one_round(s, 0.5, **states) is None  # try_sample_target then checks the shared draws, as before
    assert [x[0] for x in library.seen] == ["open", "draw"] and calls == []


def test_off_is_the_path_there_was(setting):
    s, library, calls = speculator(False)
    one_round(s, 0.5)
    assert library.seen == [] and calls == [("picks", 4), ("accept", 0.5)]


def test_the_switch_asks_for_what_it_stands_on(monkeypatch):
    d = DSparkDeepseekV41ForCausalLM.__new__(DSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(d)
    d._draft_tokens = None
    monkeypatch.delenv("VLLM_V41_MAX_COUPLING", raising=False)
    assert not envs.VLLM_V41_MAX_COUPLING
    d.prepare_max_coupling(8)
    assert d.max_coupling is None
    monkeypatch.setenv("VLLM_V41_MAX_COUPLING", "1")
    with pytest.raises(ValueError, match="needs"):
        d.prepare_max_coupling(8)


@pytest.mark.parametrize(
    ("stages", "layers", "split", "built"),
    [(3, "14,14,12", "0", True), (5, "8,6,14,8,4", "0", False), (5, "8,6,14,8,4", "1", True)],
)
def test_where_two_workers_share_a_card_it_needs_one_split(monkeypatch, stages, layers, split, built):
    d = DSparkDeepseekV41ForCausalLM.__new__(DSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(d)
    d._draft_tokens = object()
    for name in ("VLLM_V41_MAX_COUPLING", "VLLM_V41_ACCEPT_SHARD", "VLLM_V41_PP_DIAGNOSTIC_LAYOUT"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("VLLM_V41_ONE_SPLIT", split)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", layers)
    monkeypatch.setattr(dspark_model, "_COUPLED_SHARD", True)
    monkeypatch.setattr(dspark_model, "_COUPLED_SHARD_CHECK", False)
    monkeypatch.setattr(coupled_draw, "ENABLED", True)
    last = SimpleNamespace(world_size=stages, rank_in_group=stages - 1)
    monkeypatch.setattr(dspark_model, "get_pp_group", lambda: last)
    monkeypatch.setattr(dspark_model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(dspark_model, "build_max_coupling", lambda *a: "built")
    if built:
        d.prepare_max_coupling(8)
        assert d.max_coupling == "built"
    else:
        with pytest.raises(ValueError, match="MAX_COUPLING needs VLLM_V41_ONE_SPLIT=1"):
            d.prepare_max_coupling(8)
        assert d.max_coupling is None


def test_the_count_of_foreign_guesses_is_looked_at_without_waiting(setting, monkeypatch):
    s, library, _ = speculator(True)
    c, said = s.model.max_coupling, []
    monkeypatch.setattr(max_coupling.logger, "warning", lambda text, n: said.append(n))
    c.state[2] = 5
    for _ in range(2 * max_coupling.LOOK_EVERY):
        c._watch()
    assert said == [5]
    assert emc.MAIL_BYTES == 16 + 2 * 4 * 11 * 16 and v41.V41DSparkSpeculator is not None
