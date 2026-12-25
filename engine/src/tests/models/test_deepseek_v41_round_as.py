# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_ROUND_AS: a cut the accepted answers did not have rounds as the
inside of a stage. Layers 28 to 39 as one stage, against 28 to 35 and 36 to 39
as two, through the model's own forward loop: every sublayer must be fed the
same bytes. Four threads play the four cards.

The kernels are stand-ins with what matters here: the separate mix and collapse
add in another order than the fused transition, in FP32. The real kernels are
compared on a card, not here."""

import threading
from types import SimpleNamespace as NS

import pytest
import torch

from tests.models.test_deepseek_v41_skip_split import OWNER, Cards
from vllm.models.deepseek_v41 import model

C = 16


def mixes_from(total):
    pre = torch.sigmoid(total[:, :4])
    return pre, 2 * torch.sigmoid(total[:, 4:8]), total[:, 8:].view(-1, 4, 4).softmax(-1)


def mixes(hidden, fn, scale, base, part=None):
    h = (hidden if part is None else hidden[part]).flatten(1)
    total = h.new_zeros((len(h), 24))
    for column in range(4 * C):  # one column after the other
        total += h[:, column, None] * fn[:, column]
    return mixes_from(total * scale + base)


def collapse(hidden, pre, norm):
    return ((hidden[:, 3] * pre[:, 3, None] + hidden[:, 2] * pre[:, 2, None])
            + hidden[:, 1] * pre[:, 1, None] + hidden[:, 0] * pre[:, 0, None]).mul(norm).half()


def expand(y, hidden, post, comb, inplace=False):
    new = torch.stack([
        comb[:, 0, o, None] * hidden[:, 0] + comb[:, 1, o, None] * hidden[:, 1]
        + comb[:, 2, o, None] * hidden[:, 2] + comb[:, 3, o, None] * hidden[:, 3]
        + post[:, o, None] * y.float() for o in range(4)
    ], 1)
    return hidden.copy_(new) if inplace else new


def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
    assert y.dtype == torch.float16 and y.is_contiguous() and hidden.is_contiguous()
    assert len({len(t) for t in (hidden, y, post, comb, pre)}) == 1
    expand(y, hidden, post, comb, inplace=True)
    out = (hidden[:, 0] * pre[:, 0, None] + hidden[:, 1] * pre[:, 1, None]
           + hidden[:, 2] * pre[:, 2, None] + hidden[:, 3] * pre[:, 3, None]).mul(norm).half()
    if fn is None:
        return out, None
    h = hidden.flatten(1)
    parts = [(h[:, None, a : a + 8] * fn[:, a : a + 8]).sum(-1) for a in range(0, 4 * C, 8)]
    return out, mixes_from(sum(parts) * scale + base)  # eight columns at a time


def layer(i, seen):
    g = torch.Generator().manual_seed(i)
    w = lambda *s: torch.randn(*s, generator=g)  # noqa: E731

    def attn(x, positions, table):
        seen.append((i, "attn", x.clone()))
        return torch.cos(x.float().cumsum(0) + i).half()

    def ffn(x):
        seen.append((i, "ffn", x.clone()))
        return (x.float().tanh() * 0.5).half()

    attn.ratio = 1
    return NS(
        engram=None, attn=attn, ffn=ffn,
        attn_norm=NS(weight=w(C)), ffn_norm=NS(weight=w(C)),
        hc_attn_fn=w(24, 4 * C), hc_attn_scale=0.25, hc_attn_base=w(24),
        hc_ffn_fn=w(24, 4 * C), hc_ffn_scale=0.25, hc_ffn_base=w(24),
    )


CONFIG = NS(num_hidden_layers=40, engram_layer_ids=(1, 14))


def run(monkeypatch, rows, stages, round_as):
    cards = Cards()
    monkeypatch.setenv("VLLM_V41_MHC_PREFILL", "1")
    for name, value in dict(
        _HC_ROWS=True, _EDGE_ROWS=True, _SKIP_SPLIT=True, _PUSH_HC6=False, _HC_FUSED=True,
        _ROUND_AS=model._round_as(round_as), _PRED_STATS=False, _PREFETCH_HINTS=False,
        hc_mixes=mixes, collapse_hc=collapse, expand_hc=expand, hc_transition=transition,
        tensor_model_parallel_all_gather=cards.gather,
        get_tensor_model_parallel_rank=lambda: cards.me.rank,
        get_tensor_model_parallel_world_size=lambda: 4,
    ).items():
        monkeypatch.setattr(model, name, value)
    out, errors = [None] * 4, []

    def card(rank):
        try:
            cards.me.rank = rank
            seen, auxiliary = [], []
            layers = [layer(i, seen) for i in range(40)]
            g = torch.Generator().manual_seed(rows)
            hidden, pre = torch.randn(rows, 4, C, generator=g), torch.rand(rows, 4, generator=g)
            for first, stop in stages:
                stage = object.__new__(OWNER)
                stage.__dict__.update(
                    layers=layers, start_layer=first, end_layer=stop, norm=NS(weight=torch.ones(C)),
                    _v41_skip_layer=None, _v41_has_metadata=True, aux_hidden_state_layers=(29, 36, 38),
                    compressed_rope=None, window_rope=None, tail_engram=None, engram_io=None, pp_boundary_tap=None,
                    stage=NS(sends=("hidden", "pre"), export_source=None, sends_engram=None, tail_engram=None),
                )
                stage._init_round_as(CONFIG)
                sent = stage._forward_fused(hidden, None, pre, object(), None, auxiliary)
                if stop < 40:
                    # the receiver holds every card's own quarter
                    part = model._PrefillRows.for_stage(first, stop, rows)
                    hidden, pre = sent.tensors["hidden"].clone(), sent.tensors["pre"].clone()
                    if part is not None:
                        hidden = part.gather(hidden[part.part])
            out[rank] = seen, auxiliary, sent
        except BaseException as e:  # noqa: BLE001 - raised below
            errors.append(e)
            cards.wall.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise errors[0]
    return out


def same(a, b):
    for (seen, aux, result), (seen2, aux2, result2) in zip(a, b):
        assert [s[:2] for s in seen] == [s[:2] for s in seen2] and len(seen) == 24
        for x, y in zip(seen, seen2):
            assert x[2].isfinite().all()
            if not torch.equal(x[2], y[2]):
                return x[:2]
        assert len(aux) == len(aux2) == 3 and all(map(torch.equal, aux, aux2))
        assert torch.equal(result, result2)
    return None


@pytest.mark.parametrize("rows", [1, 6, 690, 768, 877, 1023, 3338, 4090, 4092, 4096])
def test_a_new_cut_feeds_every_sublayer_the_same(monkeypatch, rows):
    whole = run(monkeypatch, rows, [(28, 40)], "")
    assert same(whole, run(monkeypatch, rows, [(28, 36), (36, 40)], "14,28")) is None
    # today's cut: the first layer behind it is fed other words (the fault of pf23n)
    if rows > 6:
        assert same(whole, run(monkeypatch, rows, [(28, 36), (36, 40)], ""))[0] == 36


@pytest.mark.parametrize("stages, expected", [
    ([(0, 8), (8, 14), (14, 28), (28, 36), (36, 40)],
     [(False, True), (True, False), (False, False), (False, True), (True, False)]),
    ([(0, 14), (14, 28), (28, 40)], [(False, False)] * 3),
])
def test_only_the_new_cuts_change(monkeypatch, stages, expected):
    for name, value in dict(_HC_FUSED=True, _HC_ROWS=True, _EDGE_ROWS=True).items():
        monkeypatch.setattr(model, name, value)
    for text, wanted in (("14,28", expected), ("", [(False, False)] * len(stages))):
        monkeypatch.setattr(model, "_ROUND_AS", model._round_as(text))
        for (first, stop), want in zip(stages, wanted):
            stage = object.__new__(OWNER)
            stage.__dict__.update(start_layer=first, end_layer=stop)
            stage._init_round_as(CONFIG)
            assert (stage._v41_enters_inside, stage._v41_leaves_inside) == want


def test_what_it_cannot_do_stops_the_start(monkeypatch):
    for text in ("28,14", "0,14", "14,14", "40"):
        with pytest.raises(ValueError):
            model._round_as(text)
    with pytest.raises(ValueError):
        model._round_as("14;28")
    stage = object.__new__(OWNER)
    stage.__dict__.update(start_layer=14, end_layer=36)
    monkeypatch.setattr(model, "_ROUND_AS", model._round_as("20"))
    with pytest.raises(ValueError, match="layer 20, inside this stage"):
        stage._init_round_as(CONFIG)
    monkeypatch.setattr(model, "_ROUND_AS", model._round_as("14"))
    monkeypatch.setattr(model, "_HC_FUSED", False)
    with pytest.raises(ValueError, match="HC_FUSED"):
        stage._init_round_as(CONFIG)
