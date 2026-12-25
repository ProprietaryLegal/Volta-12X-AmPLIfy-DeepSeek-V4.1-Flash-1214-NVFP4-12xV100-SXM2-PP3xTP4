# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SKIP_KEYS: on a prompt chunk that stops after layer 20's attention only
that layer's stored rows, keys and window are ever read. The switch leaves out the
index scores, the attention itself and its output projection; everything the layer
writes, and all that the layers before it are fed, must stay the same bytes.

The first test runs the attention's own forward() with its kernels replaced by
recorders; the others run the model's own loop as test_deepseek_v41_skip_split does."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels.v41_rows_exchange import RowsExchange
from vllm.models.deepseek_v41 import model


def beside(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"test_deepseek_v41_{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split, skipped = beside("skip_split"), beside("skip_exchange")


def attention(monkeypatch, *, ring=True, norm_rows=True, export=True, ratio=1):
    """Layer 20's attention with plain arithmetic for its kernels; ``wrote`` lists what
    is stored and ``ran`` what only this chunk's own output needs."""
    wrote, ran = [], []
    keep = lambda name, *tensors: wrote.append((name, *[t.clone() for t in tensors]))  # noqa: E731

    def run(name, out):
        ran.append(name)
        return out

    store = NS(
        insert_compressed=lambda layer, rows, positions, valid: keep("rows", rows, positions, valid),
        stage=lambda layer, positions: keep("stage", positions),
        fill_selected=lambda *a: ran.append("fill_selected"),
    )
    a = object.__new__(model.V41Attention)
    torch.nn.Module.__init__(a)
    a.__dict__.update(
        layer=20, ratio=ratio, heads=2, groups=1, source=20, export_rows=export, ring_capable=True,
        ring_window=ring, anchor_ring=not ring, window_ring=torch.zeros(4, 8), window_cache=None, attn_sink=None,
        wq_a=lambda x: run("wq_a", x * 2), q_norm=lambda x: x, wq_b=lambda q: run("wq_b", q.repeat(1, 128)),
        wkv=lambda x: x + 1, kv_norm=lambda x: x * 0.5,
        compressor=lambda x, positions, profile=False: x * 3,
    )

    class Indexer:
        k_cache = None

        def prepare_keys(self, latent, positions, valid, *rest):
            keep("keys", latent, positions, valid)
            return (latent * 0.25).half()

        def __call__(self, *a):
            return run("indexer", torch.zeros(1))

    a.__dict__["indexer"] = Indexer()
    a.shared = NS(
        prep_stream=None, store=store, layers={20: a}, topk=None, valid=None, export=None,
        metadata=NS(slot_mapping=torch.arange(4096), block_table=None, block_size=16),
        step_angles=lambda ratio: None,
    )
    if not ring:
        a.__dict__["window_cache"] = NS(metadata=lambda: a.shared.metadata, kv_cache=None)

    class Rows:
        part = slice(0, None)

        @staticmethod
        def split(tokens):
            return Rows

        gather = staticmethod(lambda local: local)

    for name, value in dict(
        FUSE_ATTN_PREP=False, FUSE_ATTN_POST=False, _QKV_ROWS=norm_rows, _NORM_ROWS=norm_rows,
        _PREFILL_SCRATCH_REUSE=False, _PrefillRows=Rows, _full_prompt=lambda x: norm_rows,
        apply_rope=lambda x, positions, table, inverse=False: x.half(),
        attention_qdq=lambda x, **how: x,
        insert_window_ring=lambda ring, window, positions, valid: keep("ring", window, positions, valid),
        insert_latents=lambda cache, window, positions, valid, *a, **k: keep("window", window, positions, valid),
        attend_paged_latents=lambda query, *a, **k: run("attend", query),
        dense_tm=NS(fused=lambda layer, x: None),
    ).items():
        monkeypatch.setattr(model, name, value)
    monkeypatch.setattr(model.V41Attention, "project_output", lambda self, y, local_wo=False: run("project", y))
    return a, wrote, ran


@pytest.mark.parametrize("ring", [True, False])
@pytest.mark.parametrize("norm_rows", [True, False])
@pytest.mark.parametrize("export", [True, False])
@pytest.mark.parametrize("ratio", [1, 2])
def test_the_layer_writes_the_same(monkeypatch, ring, norm_rows, export, ratio):
    x, positions = torch.randn(12, 8, generator=torch.Generator().manual_seed(3)).half(), torch.arange(100, 112)
    seen = []
    for keys_only in (False, True):
        a, wrote, ran = attention(monkeypatch, ring=ring, norm_rows=norm_rows, export=export, ratio=ratio)
        out = a.forward(x, positions, None, keys_only=True) if keys_only else a.forward(x, positions, None)
        assert (out is None) == keys_only
        seen.append((wrote, ran, a.shared.export))
    (wrote, ran, export1), (wrote2, ran2, export2) = seen
    assert [w[0] for w in wrote] == [w[0] for w in wrote2]
    assert {"rows", "keys", "stage", "ring"} <= {w[0] for w in wrote}
    for one, two in zip(wrote, wrote2):
        assert all(torch.equal(p, q) for p, q in zip(one[1:], two[1:], strict=True)), one[0]
    assert (export1 is None) == (export2 is None) == (not export)
    if export:
        assert all(torch.equal(p, q) for p, q in zip(export1, export2, strict=True))
    assert {"indexer", "attend", "project"} <= set(ran)
    assert not {"indexer", "attend", "project"} & set(ran2)
    if norm_rows:
        assert ran2 == []  # not even the query is made


@pytest.mark.parametrize("lost", ["metadata", "compressor", "store", "ratio"])
def test_a_layer_without_stored_rows_is_refused(monkeypatch, lost):
    a, wrote, _ = attention(monkeypatch)
    if lost == "metadata":
        a.shared.metadata = None
    elif lost == "store":
        a.shared.store = None
    elif lost == "ratio":
        a.__dict__["ratio"] = 0
    else:
        del a.__dict__["compressor"]
    with pytest.raises(RuntimeError, match="VLLM_V41_SKIP_KEYS"):
        a.forward(torch.zeros(12, 8), torch.arange(12), None, keys_only=True)
    assert not wrote


def loop(monkeypatch, on, rows, split_on=True):
    monkeypatch.setattr(model, "_SKIP_KEYS", on)
    asked = []
    real = split.layer

    def layer(i, seen):
        one = real(i, seen)
        attn = one.attn

        def run(x, positions, table, keys_only=False):
            asked.append((i, keys_only))
            y = attn(x, positions, table)
            return None if keys_only else y

        run.ratio, run.window_ring = attn.ratio, attn.window_ring
        one.attn = run
        return one

    monkeypatch.setattr(split, "layer", layer)
    out = split.run(monkeypatch, rows, split_on)
    monkeypatch.setattr(split, "layer", real)
    return out, asked


@pytest.mark.parametrize("rows, split_on", [(4092, True), (1023, True), (65, True), (4092, False)])
def test_only_the_last_attention_is_cut_short(monkeypatch, rows, split_on):
    (old, asked), (new, asked2) = loop(monkeypatch, False, rows, split_on), loop(monkeypatch, True, rows, split_on)
    assert not any(keys_only for _, keys_only in asked)
    assert {i for i, keys_only in asked2 if keys_only} == {split.STOP}
    assert sorted(i for i, _ in asked) == sorted(i for i, _ in asked2)
    for (seen, sent, rings, whole), (seen2, sent2, rings2, whole2) in zip(old, new, strict=True):
        assert [s[:2] for s in seen] == [s[:2] for s in seen2]
        assert all(torch.equal(a[2], b[2]) for a, b in zip(seen, seen2, strict=True))
        assert rings == rings2 and torch.equal(whole, whole2) and list(sent) == list(sent2)
        assert torch.equal(sent["hidden"], sent2["hidden"]) and torch.isnan(sent2["pre"]).all()


def test_the_exchange_closes_with_one_sum_less(monkeypatch):
    """Layers 14 to 19 twice; the sum of layer 20's output is not made any more."""
    monkeypatch.setattr(model, "_SKIP_KEYS", True)
    closed, real = [], RowsExchange.close
    monkeypatch.setattr(RowsExchange, "close", lambda self, n: (closed.append((self.sums, n)), real(self, n)))
    boxes = skipped.prompt(monkeypatch, 14, 28, (4092, 4092))
    assert closed == [(12, 12)] * 8 and all(box.rows == 0 for box in boxes)


@pytest.mark.parametrize("fused", ["0", "1"])
def test_the_other_forward_is_refused(fused):
    """_forward_reference does not know the switch: a server that would run it does not start."""
    env = os.environ | {"VLLM_V41_SKIP_KEYS": "1", "VLLM_V41_HC_FUSED": fused}
    done = subprocess.run(
        [sys.executable, "-B", "-c", "import vllm.models.deepseek_v41.model as m; print(m._PROMPT_SWITCHES)"],
        env=env, capture_output=True, text=True, cwd=Path(__file__).parents[2],
    )
    if fused == "1":
        assert done.returncode == 0 and "VLLM_V41_SKIP_KEYS" in done.stdout, done.stderr
    else:
        assert done.returncode and "VLLM_V41_SKIP_KEYS=1 requires VLLM_V41_HC_FUSED=1" in done.stderr
