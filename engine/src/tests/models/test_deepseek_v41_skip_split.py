# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SKIP_SPLIT: a stage that stops after layer 20's attention works on
each card's own quarter of the rows until there. Every sublayer must be fed the
same bytes as without the split, and the hand-off must keep its shape and mark.

Four threads play the four cards and run the model's own forward loop; only the
arithmetic of the layers is a stand-in (row by row where the kernels are)."""

import threading
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import model

FIRST, LAST, STOP, C = 14, 28, 20, 16


def mixes(hidden, fn, scale, base, part=None):
    h = hidden if part is None else hidden[part]
    pre = torch.tanh((h * fn).sum(-1) * scale)
    return pre, pre + base, pre - base


def collapse(hidden, pre, norm):
    return torch.tanh((hidden * pre[..., None]).sum(1) * norm).half()


def expand(y, hidden, post, comb, inplace=False):
    new = torch.tanh(hidden * comb[..., None] * 0.5 + y[:, None].float() * post[..., None])
    return hidden.copy_(new) if inplace else new


def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
    expand(y, hidden, post, comb, inplace=True)
    out = collapse(hidden, pre, norm)
    return out, None if fn is None else mixes(hidden, fn, scale, base)


class Cards:
    """Rank by thread, and an all-gather that waits for all four."""

    def __init__(self):
        self.me, self.wall, self.box = threading.local(), threading.Barrier(4), [None] * 4

    def gather(self, local, dim=0):
        self.box[self.me.rank] = local
        self.wall.wait(20)
        full = torch.cat(list(self.box), dim)
        self.wall.wait(20)
        return full


def layer(i, seen):
    g = torch.Generator().manual_seed(i)
    w = lambda *s: torch.randn(*s, generator=g)  # noqa: E731

    def attn(x, positions, table):
        seen.append((i, "attn", x.clone()))
        return torch.cos(x.float().cumsum(0) + i).half()  # every row reads the rows before it

    def ffn(x):
        seen.append((i, "ffn", x.clone()))
        return (x.float().tanh() * 0.5).half()

    attn.ratio = 1
    attn.window_ring = torch.ones(3)
    return NS(
        engram=None, attn=attn, ffn=ffn,
        attn_norm=NS(weight=w(C)), ffn_norm=NS(weight=w(C)),
        hc_attn_fn=w(4, C), hc_attn_scale=0.25, hc_attn_base=w(4),
        hc_ffn_fn=w(4, C), hc_ffn_scale=0.25, hc_ffn_base=w(4),
    )


def run(monkeypatch, rows, split):
    cards = Cards()
    monkeypatch.setenv("VLLM_V41_MHC_PREFILL", "1")
    for name, value in dict(
        _HC_ROWS=True, _EDGE_ROWS=True, _SKIP_SPLIT=split, _PUSH_HC6=False,
        _PRED_STATS=False, _PREFETCH_HINTS=False,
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
            seen = []
            stage = object.__new__(OWNER)
            stage.__dict__.update(
                layers=[layer(i, seen) for i in range(40)], start_layer=FIRST, end_layer=LAST,
                _v41_skip_layer=STOP, _v41_has_metadata=True, aux_hidden_state_layers=(37, 38, 39),
                compressed_rope=None, window_rope=None, tail_engram=None, engram_io=None,
                stage=NS(sends=("hidden", "pre"), export_source=None, sends_engram=None, tail_engram=None),
            )
            g = torch.Generator().manual_seed(rows)
            hidden = torch.randn(rows, 4, C, generator=g)
            pre = torch.randn(rows, 4, generator=g)
            sent = stage._forward_fused(hidden, None, pre, object(), None, [])
            rings = [stage.layers[i].attn.window_ring.sum().item() for i in range(FIRST, LAST)]
            out[rank] = seen, sent.tensors, rings, hidden
        except BaseException as e:  # noqa: BLE001 - shown by the assertion below
            errors.append(e)
            cards.wall.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise errors[0]
    return out


OWNER = next(
    v for v in vars(model).values()
    if isinstance(v, type) and "_forward_fused" in vars(v)
)


@pytest.mark.parametrize("rows", [768, 877, 1023, 2168, 4090, 4092])
def test_every_sublayer_is_fed_the_same(monkeypatch, rows):
    old, new = run(monkeypatch, rows, False), run(monkeypatch, rows, True)
    width = (rows + 3) // 4
    for rank in range(4):
        (seen, sent, rings, whole), (seen2, sent2, rings2, own) = old[rank], new[rank]
        assert [s[:2] for s in seen] == [s[:2] for s in seen2] and seen2[-1][:2] == (STOP, "attn")
        for a, b in zip(seen, seen2):
            assert a[2].isfinite().all() and torch.equal(a[2], b[2]), a[:2]
        assert rings == rings2 and rings2[: STOP + 1 - FIRST] == [3.0] * 7 and not any(rings2[7:])
        for name in ("hidden", "pre"):
            assert sent2[name].shape == sent[name].shape and sent2[name].dtype == sent[name].dtype
        assert torch.isnan(sent2["pre"]).all()
        # the split really happened: only this card's quarter was worked on
        mine = slice(rank * width, min((rank + 1) * width, rows))
        assert torch.equal(own[mine], whole[mine])
        rest = torch.ones(rows, dtype=torch.bool)
        rest[mine] = False
        assert not torch.equal(own[rest], whole[rest])


@pytest.mark.parametrize("rows", [65, 767, 4096])
def test_other_lengths_stay_whole(monkeypatch, rows):
    old, new = run(monkeypatch, rows, False), run(monkeypatch, rows, True)
    for a, b in zip(old, new):
        assert torch.equal(a[3], b[3]) and all(torch.equal(x[2], y[2]) for x, y in zip(a[0], b[0]))


def test_the_last_stage_asks_for_nothing(monkeypatch):
    """A stage that starts behind the skip runs no layer and splits nothing."""
    monkeypatch.setattr(model, "_SKIP_SPLIT", True)
    stage = object.__new__(OWNER)
    ring = torch.ones(3)
    stage.__dict__.update(
        layers=[NS(attn=NS(window_ring=ring), engram=None)] * 40, start_layer=28, end_layer=40,
        _v41_skip_layer=STOP, _v41_has_metadata=False, aux_hidden_state_layers=(37, 38, 39),
    )
    taps = []
    out = stage._forward_fused(torch.zeros(4092, 4, C), None, None, None, None, taps)
    assert out.shape == (4092, C) and len(taps) == 3 and not ring.any()
