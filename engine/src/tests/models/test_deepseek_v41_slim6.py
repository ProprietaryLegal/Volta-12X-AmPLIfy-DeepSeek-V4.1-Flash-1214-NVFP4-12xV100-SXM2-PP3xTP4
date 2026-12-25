# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which dense launches VLLM_V41_SLIM6 and VLLM_V41_SLIM_EXPERTS6 take, and what reaches their library. No card."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41retry_bind
from vllm.model_executor.kernels import v41slim_bind as slim
from vllm.models.deepseek_v41 import dense_tm

# role: K, widths, formats, x offsets, (warps, split), the library's kind
SHAPES = {
    "qkv": (5120, [1280, 512], [4, 4], None, (4, 1), slim.QKV),
    "q_b": (1280, [8192], [1], None, (4, 1), slim.WQ_B),
    "wo_a": (4096, [1024, 1024], [1, 1], [0, 4096], (8, 2), slim.WO_A),
    "wo_b": (2048, [5120], [1], None, (4, 1), slim.WO_B),
    "shared": (5120, [576, 576], [1, 1], None, (8, 2), slim.UP),
}


def runner(monkeypatch, role, slim6):
    k, widths, formats, offsets, (warps, split), _ = SHAPES[role]
    knobs = {"WOA6": True, "QKV6": True, "QB6": True, "WOB6": True, "SHARED6": True, "QB6_XOR": True, "WOB6_XOR": True, "RETRY_QKV6": True, "SLIM6": slim6 and role != "shared", "SLIM_EXPERTS6": slim6 and role == "shared"}
    monkeypatch.setattr(dense_tm, "envs", SimpleNamespace(**{f"VLLM_V41_{n}": v for n, v in knobs.items()}))
    monkeypatch.setattr(dense_tm, "_DMV_X", True)

    def enable(self):
        self.use_x, self.warps, self.tp, self.split = True, warps, 1, split

    monkeypatch.setattr(dense_tm.SmallM, "_enable_x", enable)
    segments = []
    for width, form in zip(widths, formats):
        n = k * width
        codes = torch.zeros(n if form == 4 else n // 2, dtype=torch.uint8)
        segments.append(((codes, torch.zeros(0 if form == 4 else n // 8, dtype=torch.uint8), torch.zeros(n // 8, dtype=torch.uint8)), form, width))
    return dense_tm.SmallM(segments, k, role=role, config_widths=[1024] if role == "wo_a" else None, x_offsets=offsets)


@pytest.fixture
def calls(monkeypatch):
    """The library's own entry, the old launches, and a card that says it is sm_70."""
    seen = []

    def entry(kind, x, planes, y0, y1, stream):
        seen.append((kind, x, [planes[i] for i in range(6)], y0, y1))
        return 0

    old = lambda name: lambda *a: seen.append(name)
    monkeypatch.setattr(slim, "_library", lambda: SimpleNamespace(slim_dense=entry))
    monkeypatch.setattr(torch.ops, "v41tiles", SimpleNamespace(woa6=old("woa6"), dense6=old("dense6"), dense6_xor=old("xor"), shared6=old("shared6")), raising=False)
    monkeypatch.setattr(v41retry_bind, "qkv6", old("retry"))
    # The module that opens v41tiles needs the whole engine to import; here only its loader is called.
    package = "vllm.model_executor.layers.fused_moe"
    for name in (package, f"{package}.experts", f"{package}.experts.nvfp4_8r_native"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(_load_tiles=lambda: None, __path__=[]))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return seen


def six(role, rows=6):
    return torch.zeros(rows, 8192 if role == "wo_a" else SHAPES[role][0], dtype=torch.half)


def launch(run, role, x):
    if role != "wo_a":
        return run(x)
    layer = SimpleNamespace(v41_group_runners=[None, None], v41_group_merged=run)
    return [dense_tm.grouped_wo_a(layer, x.view(len(x), 2, 4096))]


@pytest.mark.parametrize("role", SHAPES)
def test_six_rows_reach_the_library_with_every_plane(monkeypatch, calls, role):
    run, x = runner(monkeypatch, role, True), six(role)
    out = launch(run, role, x)
    ((kind, at, planes, y0, y1),) = calls
    assert kind == SHAPES[role][5] and at == x.data_ptr()
    want = [t.data_ptr() if t.numel() else None for s in zip(run.codes, run.high, run.scale) for t in s]
    assert planes == want + [None] * (6 - len(want))
    assert (y0, y1) == (out[0].data_ptr(), out[1].data_ptr() if role in ("qkv", "shared") else None)


@pytest.mark.parametrize("role, name", [("qkv", "retry"), ("q_b", "xor"), ("wo_a", "woa6"), ("wo_b", "xor"), ("shared", "shared6")])
def test_off_keeps_the_launches_of_kit_23(monkeypatch, calls, role, name):
    launch(runner(monkeypatch, role, False), role, six(role))
    assert calls == [name]


def test_wrong_planes_and_errors_stop(monkeypatch, calls):
    run = runner(monkeypatch, "q_b", True)
    run.scale = [run.scale[0][:-16]]
    with pytest.raises(ValueError, match="wq_b"):
        run(six("q_b"))
    monkeypatch.setattr(slim, "_library", lambda: SimpleNamespace(slim_dense=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        runner(monkeypatch, "wo_b", True)(six("wo_b"))


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41slim.so").write_bytes(b"not what was built")
    (tmp_path / "v41slim.sha256").write_text("0" * 64)
    monkeypatch.setattr(slim, "__file__", str(tmp_path / "v41slim_bind.py"))
    slim._library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        slim._library()
