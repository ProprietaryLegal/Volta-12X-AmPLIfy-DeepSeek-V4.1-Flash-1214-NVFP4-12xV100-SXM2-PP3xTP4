# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_STEP_ROPE: a layer that reads the step's angles turns its rows by the
same bits as one that computes them. On CPU the kernels run in the Triton
interpreter; the four-card byte test on V100 is prefill/kern/layer_board.py."""

import os
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

from vllm.models.deepseek_v41 import model, quant_rope, step_rope  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Both sides of the table's end and of the angle where V100 cos and sin turn slow.
POSITIONS = (0, 1, 777, 16383, 16384, 65535, 105614, 105615, 105616, 131071, 250880, 524287)


def _angles(positions):
    tables = [quant_rope.rope_table(compressed=c, device=DEVICE) for c in (False, True)]
    held = step_rope.StepRope(torch.device(DEVICE))
    at = held.angles.data_ptr()
    out = held.fill(positions, *tables)
    assert out.data_ptr() == at
    return tables, out


@pytest.mark.parametrize("heads,width", ((16, 512), (8, 128), (1, 512)))
@pytest.mark.parametrize("compressed", (0, 1))
def test_turn_equals_rotate(heads, width, compressed, monkeypatch):
    positions = torch.tensor(POSITIONS, dtype=torch.int64, device=DEVICE)
    tables, angles = _angles(positions)
    n = len(POSITIONS)
    x = (torch.randn(n, heads, width, generator=torch.Generator().manual_seed(7)) * 3).half().to(DEVICE)
    want = torch.full_like(x, float("nan"))
    quant_rope._rotate[(n, heads)](
        x, positions, tables[compressed], want, tables[compressed].shape[0] - 1,
        HEADS=heads, D=width, INVERSE=False, BLOCK=width, num_warps=4, enable_fp_fusion=False,
    )
    got = x.clone()
    step_rope._turn[(n,)](got, angles[compressed], HEADS=heads, D=width, num_warps=4, enable_fp_fusion=False)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert not torch.equal(got, x)
    other = x.clone()
    step_rope._turn[(n,)](other, angles[1 - compressed], HEADS=heads, D=width, num_warps=4, enable_fp_fusion=False)
    assert not torch.equal(other, want)  # the other base must not pass


def test_rows_past_the_step_are_left_alone():
    positions = torch.arange(5, dtype=torch.int64, device=DEVICE)
    _, angles = _angles(positions)
    assert bool((angles[:, 5:] == 0).all())
    assert torch.allclose(angles[:, :5, 0], torch.cos(positions.float()).expand(2, 5), atol=1e-6)


@pytest.mark.parametrize("bad", ("rows", "shape", "dtype"))
def test_fill_refuses(bad):
    held = step_rope.StepRope(torch.device(DEVICE))
    table = quant_rope.rope_table(device=DEVICE)
    positions = torch.arange(6, device=DEVICE)
    if bad == "rows":
        positions = torch.arange(step_rope.STEP_ROWS + 1, device=DEVICE)
    if bad == "dtype":
        positions = positions.float()
    other = table[:-1] if bad == "shape" else table
    with pytest.raises(ValueError):
        held.fill(positions, table, other)


def test_a_layer_reads_its_own_base():
    shared = model._SharedAttention()
    assert shared.step_angles(2) is None
    shared.angles = torch.stack((torch.zeros(4096, 64), torch.ones(4096, 64)))
    assert float(shared.step_angles(0).max()) == 0.0  # ratio 0: window base
    assert float(shared.step_angles(1).min()) == 1.0
    assert float(shared.step_angles(2).min()) == 1.0
    assert shared.step_angles(1).is_contiguous()


def test_norm_rows_equal_the_gathered_path(monkeypatch):
    """_window_rows on the four quarters, put together, is _window_projection and
    the window line of forward on all rows; every row by its own position."""
    rows, parts = 4092, {}
    x = torch.randn(rows, 32, generator=torch.Generator().manual_seed(3))
    positions = torch.arange(100_000, 100_000 + rows)

    def layer(shared):
        a = SimpleNamespace(
            wq_a=lambda v: v * 2.0, wkv=lambda v: v + 1.0, q_norm=lambda v: v / v.norm(dim=-1, keepdim=True),
            kv_norm=lambda v: v - v.mean(-1, keepdim=True), ratio=2, shared=shared,
        )
        a._turned = lambda *args: model.V41Attention._turned(a, *args)
        return a

    monkeypatch.setattr(model.dense_tm, "fused", lambda *_: None)
    monkeypatch.setattr(model, "attention_qdq", lambda v, **_: (v * 8).round() / 8)
    monkeypatch.setattr(model, "apply_rope", lambda v, p, t: v + p[:, None].float() * t)
    monkeypatch.setattr(model, "turn", lambda v, a: v + a[: len(v), :1])
    for with_step in (False, True):
        shared = model._SharedAttention()
        if with_step:
            shared.angles = torch.zeros(2, 4096, 64)
            shared.angles[1, :rows] = positions[:, None].float() * 0.25
        a = layer(shared)
        got = []
        for rank in range(4):
            monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
            monkeypatch.setattr(model._PrefillRows, "gather", lambda self, local: local)
            got.append(model.V41Attention._window_rows(a, x, positions, 0.25))
        q, window = (torch.cat(p) for p in zip(*got))
        assert torch.equal(q, a.q_norm(x * 2.0))
        full = a.kv_norm(x + 1.0) + positions[:, None].float() * 0.25
        assert torch.equal(window, (full * 8).round() / 8)
        parts[with_step] = window
    assert torch.equal(parts[False], parts[True])
