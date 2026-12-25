# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_ROUTE4: what reaches the router's one launch, and what the experts take from it. The real runner, router
call and work plan; the libraries are stand-ins. No card."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators import custom_all_reduce
from vllm.model_executor.kernels import v41route4_bind as route4
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_native as native_module
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm.model_executor.layers.fused_moe.runner import moe_runner
from vllm.models.deepseek_v41 import expert_topp, model, six_rows

I32, BOXES = torch.int32, (4096, 8192, 12288, 16384)


@pytest.fixture
def seen(monkeypatch):
    """The library's own entry, and a card that says it is sm_70 and records a graph."""
    calls = []

    def entry(rank, box, places, dead, stream):
        calls.append((rank, [box[i] for i in range(4)], [places[i] for i in range(13)], dead))
        return 0

    monkeypatch.setenv("VLLM_V41_ROUTE4", "1")
    monkeypatch.setattr(route4, "_library", lambda: SimpleNamespace(slim_route4=entry))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(six_rows, "_router", (BOXES, 2, route4.new_work("cpu")))
    return calls


@pytest.fixture
def layer(monkeypatch):
    """An expert layer as six_rows.partials meets it; `launched` keeps what its launches were given."""
    launched = {}
    native = object.__new__(native_module.NativeV41Moe)
    native.__dict__.update(
        warm=None, cold=None, stats=None, planned=None, keep_routes=False, kept=None, max_tokens=8, group6=True, slim_six=True, tile_decode=True,
        slot_of_expert=torch.arange(384, dtype=I32).flip(0).contiguous(),
        experts=SimpleNamespace(**dict.fromkeys(("q13", "s13", "g1", "q2", "s2", "g2"))),
        _planner=SimpleNamespace(buffers=SimpleNamespace(perm=torch.zeros(48, dtype=I32), gids_hot=torch.zeros(48, dtype=I32), goff_hot=torch.zeros(49, dtype=I32))),
    )  # fmt: skip

    def forward(x, ids, weights):
        (_, *plan), = native._launches(ids)
        launched.update(plan=plan, ids=ids, weights=weights)
        native.kept = weights
        return torch.zeros(36, 5120, dtype=torch.half)

    ffn = SimpleNamespace(
        gate=model.V41Gate.__new__(model.V41Gate), live=None, routed=None, scale=1.5, prune_routes=True,
        shared=lambda x: torch.zeros(6, 5120, dtype=torch.half),
    )  # fmt: skip
    torch.nn.Module.__init__(ffn.gate)
    ffn.gate.weight = torch.nn.Parameter(torch.zeros(384, 5120, dtype=torch.bfloat16), requires_grad=False)
    ffn.gate.bias = torch.nn.Parameter(torch.zeros(384), requires_grad=False)
    ffn.gate.temperature = 1.0
    runner = object.__new__(moe_runner.MoERunner)
    runner.__dict__.update(
        gate=None, _shared_experts=None, layer_name="0",
        _quant_method=SimpleNamespace(is_monolithic=False, apply=lambda layer, x, topk_weights, topk_ids, **_: forward(x, topk_ids, topk_weights), native_moe=native),
        router=CustomRoutingRouter(6, 384, lambda **given: model.V41MoE._route(ffn, **given)),
        moe_config=SimpleNamespace(dp_size=1, pcp_size=1),
    )  # fmt: skip
    monkeypatch.setattr(moe_runner.MoERunner, "_sequence_parallel_context", lambda self: nullcontext())
    stand = SimpleNamespace(ensure_moe_quant_config_init=lambda: None)

    def forward_partials(x, scores):
        launched["scores"] = scores
        return runner._forward_impl(stand, x, scores, None, None), ffn.shared(x)

    ffn.experts = SimpleNamespace(top_k=6, quant_method=runner._quant_method, forward_partials=forward_partials)
    monkeypatch.setattr(torch.ops, "v41astra", SimpleNamespace(group6=lambda ids, place, *plan: launched.update(group6=plan)), raising=False)
    monkeypatch.setattr(model, "_gate_projection", lambda x, w: launched.setdefault("gate", torch.zeros(6, 384)))
    monkeypatch.setattr(model, "_ROUTER_FUSED", True)
    monkeypatch.setattr(model, "route_topk", lambda *a, **k: launched.setdefault("picks", (torch.zeros(6, 6), torch.zeros(6, 6, dtype=I32))))
    return ffn, native, launched


X = torch.zeros(6, 5120, dtype=torch.half)


def test_every_buffer_reaches_the_library_and_its_results_the_experts(seen, layer):
    ffn, native, launched = layer
    ffn.live = SimpleNamespace(input_ids=torch.zeros(6, dtype=I32), drafts=torch.ones(1, dtype=I32), dead=129279)
    rows = six_rows.partials(ffn, X)
    ((rank, boxes, places, dead),) = seen
    work = six_rows._router[2]
    given = [X, ffn.gate.weight, ffn.gate.bias, ffn.live.input_ids, ffn.live.drafts, native.slot_of_expert, *work]
    assert (rank, boxes, dead) == (2, list(BOXES), 129279)
    assert places == [t.data_ptr() for t in (*given, launched["weights"], launched["ids"], *launched["plan"])]
    assert rows.weights is launched["weights"] and rows.weights.shape == (6, 6)
    assert [t.shape[0] for t in launched["plan"]] == [36, 36, 37]
    assert not {"gate", "picks", "group6"} & set(launched)
    assert ffn.routed is None and native.planned is None and not native.keep_routes


def test_without_doubtful_rows_the_launch_reads_no_tokens(seen, layer):
    six_rows.partials(layer[0], X)
    assert seen[0][2][3:5] == [None, None] and seen[0][3] == 0


def test_off_the_three_launches_stay(monkeypatch, seen, layer):
    monkeypatch.setenv("VLLM_V41_ROUTE4", "0")
    ffn, native, launched = layer
    six_rows.partials(ffn, X)
    assert not seen and {"gate", "picks", "group6"} <= set(launched)
    buffers = native._planner.buffers
    assert [t.data_ptr() for t in launched["plan"]] == [t.data_ptr() for t in (buffers.perm, buffers.gids_hot, buffers.goff_hot)]


def test_a_failed_call_leaves_no_plan_behind(seen, layer):
    ffn, native, _ = layer
    ffn.experts.forward_partials = lambda *a: 1 / 0
    with pytest.raises(ZeroDivisionError):
        six_rows.partials(ffn, X)
    assert ffn.routed is None and native.planned is None and not native.keep_routes


def test_a_plan_of_other_experts_stops(seen, layer):
    _, native, _ = layer
    native.planned = route4.empty_routes("cpu")
    with pytest.raises(RuntimeError, match="other experts"):
        native._launches(torch.zeros(6, 6, dtype=I32))


@pytest.mark.parametrize("what", ["scale", "temperature", "top_k", "pruned", "cold"])
def test_another_router_stops(monkeypatch, seen, layer, what):
    ffn, native, _ = layer
    if what == "pruned":
        monkeypatch.setattr(expert_topp, "active_rule", lambda *a: "a rule")
    else:
        owner, name, value = {"scale": (ffn, "scale", 2.0), "temperature": (ffn.gate, "temperature", 2.0), "top_k": (ffn.experts, "top_k", 3), "cold": (native, "cold", object())}[what]
        monkeypatch.setattr(owner, name, value)
    with pytest.raises(ValueError, match="six experts"):
        six_rows.partials(ffn, X)
    assert not seen


def test_outside_a_graph_or_before_prepare_it_stops(monkeypatch, seen, layer):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(RuntimeError, match="after prepare"):
        six_rows.partials(layer[0], X)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(six_rows, "_router", None)
    with pytest.raises(RuntimeError, match="after prepare"):
        six_rows.partials(layer[0], X)
    assert not seen


@pytest.mark.parametrize("missing", ["VLLM_V41_SETTLE6", "VLLM_V41_GATE6", "VLLM_V41_ROUTE6", "VLLM_V41_GROUP6"])
def test_the_launches_it_stands_for_must_be_chosen(monkeypatch, seen, missing):
    for name in {*six_rows._ROUTE_NEEDS, *six_rows._NEEDS}:
        monkeypatch.setenv(name, "0" if name == missing else "1")
    with pytest.raises(ValueError, match=f"ROUTE4 needs {missing}"):
        six_rows.prepare(torch.device("cpu"))


def test_an_error_of_the_launch_stops(monkeypatch, seen, layer):
    monkeypatch.setattr(route4, "_library", lambda: SimpleNamespace(slim_route4=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        six_rows.partials(layer[0], X)


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41route4.so").write_bytes(b"not what was built")
    (tmp_path / "v41route4.sha256").write_text("0" * 64)
    monkeypatch.setattr(route4, "__file__", str(tmp_path / "v41route4_bind.py"))
    route4._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        route4._library()


def test_the_mailbox_is_as_large_as_its_library_says(monkeypatch):
    lib = SimpleNamespace(slim_route4=lambda: 0, slim_route4_open=lambda: 0, slim_route4_bytes=lambda: route4.BYTES + 16)
    monkeypatch.setattr(route4.ct, "CDLL", lambda path: lib)
    with pytest.raises(RuntimeError, match="mailbox"):
        route4.load("v41route4.so")


@pytest.mark.parametrize("split, router", [(False, False), (True, False), (False, True), (True, True)])
def test_the_mailboxes_lie_one_after_the_other(monkeypatch, split, router):
    monkeypatch.setenv("VLLM_V41_SPLIT_QKV6", str(int(split)))
    monkeypatch.setenv("VLLM_V41_ROUTE4", str(int(router)))
    placed, end = custom_all_reduce._launch_mailboxes(4096)
    assert [name for name, *_ in placed] == ["split_qkv6"] * split + ["route4"] * router
    at = 4096
    for _, bind, start in placed:
        assert start == at and start % 16 == 0
        at += bind.BYTES
    assert end == at
