# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_LOAD_AHEAD: the same bytes in the same slots as without it, and a wrong file is refused. No card.

What is right comes from the loader without the switch, whose sets serve today.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe import layer as moe_layer
from vllm.model_executor.layers.fused_moe.experts import expert_pack576 as fmt
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_native as native
from vllm.model_executor.layers.fused_moe.experts import pack_ahead
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import QpnFragmentOrder, qpn_prepack
from vllm.model_executor.layers.quantization import gguf_moe
from vllm.model_executor.model_loader import gguf_loader

EXPERTS = 20  # not a multiple of a part
CPU = torch.device("cpu")
SET = ("q13", "s13", "q2", "s2", "g1", "g2")


def record(rng):
    """One expert's bytes in the pack's field order: any code, scales in the window real ones lie in."""
    parts = []
    for n, k in ((576, 5120), (576, 5120), (5120, 576)):
        parts += [rng.integers(0, 256, n * k // 2, np.uint8), rng.integers(108, 125, n * k // 32, np.uint8)]
    return np.concatenate(parts)


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    """Two layers of rank 1, the ids dealt out of order over the two files, as in the real packs."""
    root, rng, files = tmp_path_factory.mktemp("packs"), np.random.default_rng(5), {}
    for layer in (3, 4):
        ids = rng.permutation(EXPERTS)
        for tier, part in (("hot", ids[:17]), ("cold", ids[17:])):
            data = np.stack([record(rng) for _ in part])
            key = fmt.FileKey(layer, 1, tier)
            data.tofile(root / key.name)
            files[key] = fmt.PackedFile(key, tuple(map(int, part)), "0" * 64, hashlib.sha256(data).hexdigest())
    return SimpleNamespace(root=root, files=files)


@pytest.fixture
def host(monkeypatch):
    """The builder on the host: a card that says it is sm_70, and the set itself in place of the layer around it."""
    monkeypatch.setattr(native, "NUM_EXPERTS", EXPERTS)
    monkeypatch.setattr(native, "_cuda_index", lambda device: 0)
    monkeypatch.setattr(native, "qpn_fragment_order", lambda index: QpnFragmentOrder.M8N8K4)
    monkeypatch.setattr(native.tiers, "slot_maps", lambda tier: SimpleNamespace(hot=np.arange(EXPERTS), cold=np.full(EXPERTS, -1)))
    monkeypatch.setattr(native, "NativeV41Moe", lambda hot_set, *a, **kw: hot_set)


def build(pack, layer, ahead):
    cfg = SimpleNamespace(
        packs=pack.root, packed=pack, layout=fmt.Layout.PACKED, prefill_warm=None, group_plan=None, swiglu=None, prefill_swiglu=None, prefill_rb=None
    )  # fmt: skip
    tier = np.full(EXPERTS, native.tiers.Tier.HOT, np.int8)
    return native.build_layer(cfg, layer, 1, tier, None, CPU, 6, None, ahead=ahead)


def test_same_set_as_without_the_switch(pack, host):
    with pack_ahead.PackAhead(pack, [3, 4], 1) as ahead:
        for layer in (3, 4):
            want, got = build(pack, layer, None), build(pack, layer, ahead)
            assert got.order is want.order and got.layout is want.layout
            for name in SET:
                w, g = getattr(want, name), getattr(got, name)
                assert g.shape == w.shape and g.dtype == w.dtype and g.is_contiguous() and torch.equal(g, w), (layer, name)
        assert len({float(v) for v in want.g1}) > 0 and not torch.equal(want.q13[0], want.q13[1])


@pytest.mark.parametrize("n,k", [(32, 64), (1152, 5120), (5120, 576), (96, 640)])
def test_permutation(n, k):
    draw = torch.Generator().manual_seed(n)
    codes = torch.randint(0, 256, (3, n, k // 2), dtype=torch.uint8, generator=draw)
    scales = torch.randint(0, 256, (3, n, k // 32), dtype=torch.uint8, generator=draw)
    qc, qs = pack_ahead.permute(codes, scales, QpnFragmentOrder.M8N8K4)
    for e in range(3):
        wc, ws = qpn_prepack(codes[e], scales[e], 32, QpnFragmentOrder.M8N8K4)
        assert torch.equal(qc[e].view(-1), wc) and torch.equal(qs[e].view(-1), ws)


def test_the_other_card_order_is_refused():
    with pytest.raises(ValueError, match="only qpn_prepack"):
        pack_ahead.permute(torch.zeros(1, 32, 32, dtype=torch.uint8), torch.zeros(1, 32, 2, dtype=torch.uint8), QpnFragmentOrder.M16N8K8)


def test_a_changed_byte_or_a_short_file_is_refused(pack, tmp_path):
    for key in pack.files:
        (tmp_path / key.name).write_bytes((pack.root / key.name).read_bytes())
    path = tmp_path / fmt.FileKey(4, 1, "cold").name
    whole = path.read_bytes()
    for wrong, why in ((whole[:-1] + bytes([whole[-1] ^ 1]), "digest"), (whole[:-1], "size")):
        path.write_bytes(wrong)
        with pack_ahead.PackAhead(SimpleNamespace(root=tmp_path, files=pack.files), [3, 4], 1) as ahead:
            assert len(ahead.take(3)) == 2
            with pytest.raises(ValueError, match=f"packed {why} mismatch"):
                ahead.take(4)


def test_order_and_partition_are_held(pack, host):
    with pack_ahead.PackAhead(pack, [3, 4], 1) as ahead:
        with pytest.raises(ValueError, match="layer 4 asked for"):
            ahead.take(4)
        files = ahead.take(3)
        with pytest.raises(ValueError, match="not each of the"):
            native.NativeExpertSet.from_files(files[:1], CPU)
        with pytest.raises(ValueError, match="not each of the"):
            native.NativeExpertSet.from_files((*files, files[1]), CPU)
        ahead.take(4)
        with pytest.raises(ValueError, match="layer 4 asked for"):
            ahead.take(4)


@pytest.mark.parametrize("on", [False, True])
def test_the_loader_reads_ahead_only_with_the_switch(pack, monkeypatch, on):
    """The loader's own entry over a stage of two layers; the builder records what it is given."""

    class Method:
        native_moe = None

    class Layer(torch.nn.Module):
        def __init__(self, layer_id):
            super().__init__()
            self.layer_id, self.tp_rank, self.tp_size, self.expert_map, self.quant_method = layer_id, 1, 4, None, Method()

    monkeypatch.setattr(moe_layer, "FusedMoE", Layer)
    monkeypatch.setattr(gguf_moe, "GGUFNativeMoEMethod", Method)
    for name, value in (("synchronize", None), ("mem_get_info", (2**34, 2**35))):
        monkeypatch.setattr(torch.cuda, name, lambda *a, value=value: value)
    seen = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: seen.append("buffers given back"))
    monkeypatch.setattr(envs, "VLLM_V41_LOAD_AHEAD", on, raising=False)
    plan = SimpleNamespace(
        layers=range(3, 5), residency={3: (list(range(384)), []), 4: (list(range(384)), [])}, reserve_bytes=0, hot_budget_bytes=0
    )
    monkeypatch.setattr(native, "plan_stage", lambda *a: plan)
    monkeypatch.setattr(gguf_loader, "record_two_tier_digest", lambda plan: "0")

    def build_layer(cfg, layer, rank, tier, iq, device, max_tokens, stage_prefill, ahead):
        seen.append((layer, rank, ahead if ahead is None else [f.ids for f in ahead.take(layer)]))
        return layer

    monkeypatch.setattr(native, "build_layer", build_layer)
    loader = gguf_loader.GGUFModelLoader.__new__(gguf_loader.GGUFModelLoader)
    loader.nvfp4_8r = SimpleNamespace(residency=native.tiers.TwoTier(), packed=pack)
    model = torch.nn.ModuleList([Layer(4), Layer(3)])
    loader._attach_nvfp4_8r(model, torch.device("cuda", 0), 0)
    ids = {n: [pack.files[fmt.FileKey(n, 1, t)].ids for t in ("hot", "cold")] for n in (3, 4)}
    back = ["buffers given back"]
    assert seen == back + [x for n in (3, 4) for x in [(n, 1, ids[n] if on else None)] + back * on]
    assert [m.quant_method.native_moe for m in model] == [4, 3]
    if on:
        loader.nvfp4_8r.packed = None
        with pytest.raises(ValueError, match="requires the packed576"):
            loader._attach_nvfp4_8r(model, torch.device("cuda", 0), 0)
