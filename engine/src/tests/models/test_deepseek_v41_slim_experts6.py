# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which launches of the routed experts VLLM_V41_SLIM_EXPERTS6 takes, and what reaches its library. No card."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41slimx_bind as slimx
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_native as native


@pytest.fixture
def seen(monkeypatch):
    """The library's own entry, the launches it replaces, and a card that says it is sm_70."""
    calls = []

    def entry(down, unroll, places, y, stream):
        calls.append((bool(down), unroll, [places[i] for i in range(7)], y))
        return 0

    names = ("w13", "w13_six", "w2", "w2_six", "swiglu")
    monkeypatch.setattr(slimx, "_library", lambda: SimpleNamespace(slim_six=entry))
    monkeypatch.setattr(torch.ops, "v41tiles", SimpleNamespace(**{n: lambda *a, n=n: calls.append(n) for n in names}), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return calls


def experts(slim_six):
    """One layer's experts, sizes as on a card.."""
    plane = lambda n, k: torch.empty(384, n, k, dtype=torch.uint8)
    e = SimpleNamespace(q13=plane(1152, 2560), s13=plane(1152, 160), g1=torch.empty(384), q2=plane(5120, 288), s2=plane(5120, 18), g2=torch.empty(384))
    return SimpleNamespace(
        max_tokens=48, stats=None, tile_decode=True, six_w13=True, six_w2=True, slim_six=slim_six, act6=True, warm=None, keep_routes=True,
        y13=torch.empty(288, 1152, dtype=torch.half), inter=torch.empty(288, 576, dtype=torch.half), y2=torch.empty(288, 5120, dtype=torch.half), out=torch.empty(48, 5120),
        _route_plan=lambda ids: ([(e, *(torch.empty(n, dtype=torch.int32) for n in (ids.numel(), ids.numel(), ids.numel() + 1)))], None),
    ), e  # fmt: skip


def forward(layer, m):
    x = torch.empty(m, 5120, dtype=torch.half)
    native.NativeV41Moe.forward(layer, x, torch.zeros(m, 6, dtype=torch.int32), torch.zeros(m, 6))
    return x


def test_six_rows_take_both_multiplies(seen):
    layer, e = experts(True)
    plan = layer._route_plan(torch.zeros(6, 6))
    layer._route_plan = lambda ids: plan
    _, perm, ids, off = plan[0][0]
    x = forward(layer, 6)
    at = lambda *ts: [t.data_ptr() for t in ts]
    up, act, down = seen
    assert up == (False, slimx.UNROLL[False], at(e.q13, e.s13, e.g1, x, perm, ids, off), layer.y13.data_ptr())
    assert act == "swiglu"
    assert down == (True, slimx.UNROLL[True], at(e.q2, e.s2, e.g2, layer.inter, perm, ids, off), layer.y2.data_ptr())


@pytest.mark.parametrize("slim_six, m, names", [(False, 6, ["w13_six", "swiglu", "w2_six"]), (True, 12, ["w13", "w2"])])
def test_off_and_other_sizes_keep_the_launches_of_kit_23(seen, slim_six, m, names):
    layer, _ = experts(slim_six)
    layer._swiglu_kernel = lambda *a: None
    forward(layer, m)
    assert seen == names


def test_a_wrong_plane_and_an_error_stop(seen, monkeypatch):
    layer, e = experts(True)
    e.s13 = e.s13[:, :, :-1]
    with pytest.raises(ValueError, match="v41slimx"):
        forward(layer, 6)
    monkeypatch.setattr(slimx, "_library", lambda: SimpleNamespace(slim_six=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        forward(experts(True)[0], 6)


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41slimx.so").write_bytes(b"not what was built")
    (tmp_path / "v41slimx.sha256").write_text("0" * 64)
    monkeypatch.setattr(slimx, "__file__", str(tmp_path / "v41slimx_bind.py"))
    slimx._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        slimx._library()
