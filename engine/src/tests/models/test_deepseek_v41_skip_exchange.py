# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SKIP_SPLIT with VLLM_V41_ROWS_EXCHANGE: a long prompt sends one skipped
chunk after another through the stage that holds layer 20. Each must leave the
exchange closed with the sums it really made, or the next chunk stops the server.

The stand-ins and the four threads are those of test_deepseek_v41_skip_split; the
exchange's open() and close() are the engine's own."""

import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels.v41_rows_exchange import SUM_ROWS, RowsExchange
from vllm.models.deepseek_v41 import model

spec = importlib.util.spec_from_file_location(
    "skip_split", Path(__file__).with_name("test_deepseek_v41_skip_split.py")
)
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)


def exchange():
    one = object.__new__(RowsExchange)
    one.rows, one.sums, one.wrong = 0, 0, None
    one.carries = lambda local, rows: False
    return one


def prompt(monkeypatch, first, last, chunks, skip=split.STOP):
    """The same worker's forwards, one a chunk; returns each card's exchange."""
    cards = split.Cards()
    monkeypatch.setenv("VLLM_V41_MHC_PREFILL", "1")
    boxes = [exchange() for _ in range(4)]
    for name, value in dict(
        _HC_ROWS=True, _EDGE_ROWS=True, _SKIP_SPLIT=True, _PUSH_HC6=False, _ROWS_EXCHANGE=True,
        _PRED_STATS=False, _PREFETCH_HINTS=False,
        hc_mixes=split.mixes, collapse_hc=split.collapse, expand_hc=split.expand, hc_transition=split.transition,
        tensor_model_parallel_all_gather=cards.gather,
        get_tensor_model_parallel_rank=lambda: cards.me.rank,
        get_tensor_model_parallel_world_size=lambda: 4,
        _rows_exchange=lambda: boxes[cards.me.rank],
    ).items():
        monkeypatch.setattr(model, name, value)
    errors = []

    def summed(box, run):
        def sublayer(x, *rest, keys_only=False):
            if keys_only:  # VLLM_V41_SKIP_KEYS: no output, so no sum of it
                return None
            if box.rows >= SUM_ROWS:
                box.sums += 1  # what scatter() counts for each four-card sum
            return run(x, *rest)

        sublayer.ratio, sublayer.window_ring = 1, torch.ones(3)
        return sublayer

    def card(rank):
        try:
            cards.me.rank = rank
            layers = [split.layer(i, []) for i in range(40)]
            for one in layers:
                one.attn, one.ffn = summed(boxes[rank], one.attn), summed(boxes[rank], one.ffn)
            stage = object.__new__(split.OWNER)
            stage.__dict__.update(
                layers=layers, start_layer=first, end_layer=last,
                _v41_skip_layer=skip, _v41_has_metadata=True, aux_hidden_state_layers=(37, 38, 39),
                compressed_rope=None, window_rope=None, tail_engram=None, engram_io=None, pp_boundary_tap=None,
                stage=NS(sends=("hidden", "pre"), export_source=None, sends_engram=None, tail_engram=None),
            )
            for rows in chunks:
                g = torch.Generator().manual_seed(rows)
                hidden = torch.randn(rows, 4, split.C, generator=g)
                stage._forward_fused(hidden, None, torch.randn(rows, 4, generator=g), object(), None, [])
        except BaseException as e:  # noqa: BLE001 - raised below
            errors.append(e)
            cards.wall.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
    return boxes


@pytest.mark.parametrize("last", [28, 36])
@pytest.mark.parametrize("chunks", [(4092, 4092, 4092), (4092, 1024), (800, 4092)])
def test_skipped_chunks_follow_each_other(monkeypatch, last, chunks):
    for box in prompt(monkeypatch, 14, last, chunks):
        assert box.rows == 0


def test_a_whole_chunk_after_a_skipped_one(monkeypatch):
    for box in prompt(monkeypatch, 14, 28, (4092, 4092), skip=None):
        assert box.rows == 0 and box.sums == 28


def test_a_lost_sum_still_stops_the_server(monkeypatch):
    boxes = []
    real = RowsExchange.close
    monkeypatch.setattr(RowsExchange, "close", lambda self, sums: (boxes.append(sums), real(self, sums + 1)))
    with pytest.raises(RuntimeError, match="expected 14"):
        prompt(monkeypatch, 14, 28, (4092,))
    assert set(boxes) == {13}  # layers 14 to 19 twice, layer 20's attention once


def test_the_key_scores_of_a_chunk_are_never_taken_for_a_layers_sum():
    """Both go through the same four-card sum, and the exchange knows a layer's sum by
    its shape alone, (rows, 5120) in FP16. With exactly 5,120 keys in reach (a prompt of
    5,120 or 10,240 tokens) the scores have that width too; what keeps them apart is that
    they are summed in tiles of 800 rows, under the 820 from which the exchange takes."""
    from vllm import envs
    from vllm.model_executor.kernels.v41_rows_exchange import MAX_ROWS, WIDTH
    from vllm.models.deepseek_v41.index_fuse import today_tile

    tile = today_tile(int(envs.VLLM_V41_INDEX_TILE_MB) << 20, 8, WIDTH)
    one = exchange()
    for rows in range(SUM_ROWS, MAX_ROWS + 1):
        one.rows = rows
        assert one.takes(torch.empty(rows, WIDTH, dtype=torch.float16, device="meta").contiguous())
        for part in {min(tile, rows), rows % tile}:
            assert not one.takes(torch.empty(part, WIDTH, dtype=torch.float16, device="meta"))
