# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROWS_EXCHANGE without cards: learning the order NCCL adds in, and
the count that ties a chunk's sums to its layers. The kernel itself is tested on
the cards against NCCL (check mode does it again inside the engine).
"""

import random
from collections.abc import Callable

import pytest
import torch

from vllm.model_executor.kernels import v41_rows_exchange as rx

pytestmark = pytest.mark.cpu_test
CPU = torch.device("cpu")
CARDS = 4


def pieces() -> list[slice]:
    # NCCL 2.27.5, four cards: twelve channels, the last one shorter, each in four.
    count = rx.MAX_ROWS * rx.WIDTH
    channel = -(-count // 49152) * 4096
    starts = [c * channel + q * (channel // 4) for c in range(11) for q in range(4)]
    tail = (count - 11 * channel) // 4
    starts += [11 * channel + q * tail for q in range(4)]
    return [slice(a, b) for a, b in zip(starts, [*starts[1:], count])]


def four_cards(orders: list[tuple[int, int]]) -> Callable[[torch.Tensor], torch.Tensor]:
    """A sum over four cards whose samples are the witness sets, one set a call."""
    calls = iter(rx._WITNESS)

    def add(mine: torch.Tensor) -> torch.Tensor:
        values = [torch.tensor(v).half() for v in next(calls)[0]]
        assert mine.shape == (rx.MAX_ROWS, rx.WIDTH)
        out = torch.empty(mine.numel(), dtype=torch.float16)
        for part, (third, fourth) in zip(pieces(), orders):
            first, second = (k for k in range(CARDS) if k not in (third, fourth))
            total = (values[first] + values[second]).half()
            total = (total + values[third]).half()
            out[part] = (total + values[fourth]).half()
        return out.view_as(mine)

    return add


def test_learns_every_order() -> None:
    known = [(c, d) for c in range(CARDS) for d in range(CARDS) if c != d]
    rng = random.Random(1223)
    orders = known * 4
    rng.shuffle(orders)
    assert len(orders) == len(pieces()) == rx.PIECES
    codes = rx.learn_orders(2, CPU, four_cards(orders))
    assert [(c & 3, c >> 2) for c in codes] == orders


def test_refuses_another_arithmetic() -> None:
    calls = iter(rx._WITNESS)

    def add_once(mine: torch.Tensor) -> torch.Tensor:  # FP32, rounded once
        return torch.full_like(mine, sum(next(calls)[0]))

    with pytest.raises(RuntimeError, match="no single known order"):
        rx.learn_orders(0, CPU, add_once)


def test_refuses_a_mixed_piece() -> None:
    right = four_cards([(2, 3)] * rx.PIECES)

    def one_word_off(mine: torch.Tensor) -> torch.Tensor:
        out = right(mine)
        out.view(-1)[pieces()[17].stop - 1] += 1
        return out

    with pytest.raises(RuntimeError, match="1 of 48"):
        rx.learn_orders(0, CPU, one_word_off)


def bare() -> rx.RowsExchange:
    exchange = object.__new__(rx.RowsExchange)
    exchange.rows = exchange.sums = exchange.checked = 0
    exchange.wrong = None
    exchange.rank = 3
    return exchange


def test_takes_only_an_open_chunks_sums() -> None:
    exchange = bare()
    x = torch.zeros(877, rx.WIDTH, dtype=torch.float16)
    assert not exchange.takes(x)
    exchange.open(877)
    assert exchange.takes(x)
    assert not exchange.takes(x[:6])
    assert not exchange.takes(x.float())
    assert not exchange.takes(x[:, :512])
    assert not exchange.takes(torch.zeros(rx.WIDTH, 877, dtype=torch.float16).t())
    with pytest.raises(RuntimeError, match="still open"):
        exchange.open(877)
    with pytest.raises(RuntimeError, match="0 sums"):
        exchange.close(28)
    assert not exchange.takes(x)
    exchange.open(819)  # the engine's own kernel adds these
    assert not exchange.takes(x[:819])
    exchange.close(28)


@pytest.mark.parametrize("rows", [768, 820, 877, 4092, 4096])
def test_quarters_cover_the_chunk(rows: int) -> None:
    exchange, covered = bare(), []
    for exchange.rank in range(CARDS):
        part = exchange._part(rows)
        covered += range(rows)[part]
    assert covered == list(range(rows))
