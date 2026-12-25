# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host buffers of the step's tables while the card is behind.

The real tables and their real kernel (Triton's interpreter). Only the card is
played: a list of launched kernels that runs when the test says so. Run with
TRITON_INTERPRET=1."""

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.block_table import BlockTables


class Card:
    """Runs what was launched, in order, up to where the test lets it."""

    def __init__(self) -> None:
        self.queue: list[Callable[[], None]] = []
        self.done = 0
        self.asked = True

    def launch(self, work: Callable[[], None]) -> None:
        self.queue.append(work)

    def run(self, count: int | None = None) -> None:
        end = len(self.queue) if count is None else self.done + count
        while self.done < end:
            self.queue[self.done]()
            self.done += 1


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> Card:
    card = Card()

    class Buffer:
        def __init__(self, size, dtype) -> None:
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np, self.uva = self.cpu.numpy(), self.cpu

        def mark(self) -> SimpleNamespace:
            place = len(card.queue)

            def query() -> bool:
                if not card.asked:
                    raise RuntimeError("the card does not answer")
                return card.done >= place

            return SimpleNamespace(query=query)

    kernel = buffer_utils._apply_write_kernel

    class Launch:
        def __getitem__(self, grid):
            return lambda *a, **k: card.launch(lambda: kernel[grid](*a, **k))

    monkeypatch.setattr(buffer_utils, "UvaBuffer", Buffer)
    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", Launch())
    monkeypatch.setattr(  # without pinned memory, which needs a card
        buffer_utils, "async_tensor_h2d", lambda data, dtype, device: torch.tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(buffer_utils, "_DEFAULT_MAX_CONCURRENCY", 3)  # three stages
    return card


def tables() -> BlockTables:
    return BlockTables([16], 8, 64, [40], torch.device("cpu"), [16])


def give(table: BlockTables, chat: int, blocks: list[int]) -> None:
    table.append_block_ids(chat, (blocks,), overwrite=False)
    table.apply_staged_writes()


def test_every_chat_keeps_its_blocks_while_the_card_is_behind(card: Card) -> None:
    """Five steps give blocks before the card has run the first one's write:
    three chats that write beside a read that is cut (their count + 2)."""
    table = tables()
    for chat in range(5):
        give(table, chat, [100 * (chat + 1) + i for i in range(chat + 1)])
    card.run()
    for chat in range(5):
        row = table.block_tables[0].gpu[chat, : chat + 1].tolist()
        assert row == [100 * (chat + 1) + i for i in range(chat + 1)], f"chat {chat}"
    assert not table.block_tables[0].gpu[5:].any()


def test_random_steps_with_a_card_that_is_behind(card: Card) -> None:
    random = np.random.default_rng(44)
    table, wanted, number = tables(), [[] for _ in range(8)], 1
    for _ in range(300):
        chat = int(random.integers(8))
        if len(wanted[chat]) > 36:
            table.num_blocks.np[0, chat], wanted[chat] = 0, []  # the chat ended
        blocks = list(range(number, number + int(random.integers(1, 4))))
        number += len(blocks)
        give(table, chat, blocks)
        wanted[chat] += blocks
        if random.random() < 0.3:
            card.run(int(random.integers(0, len(card.queue) - card.done + 1)))
    card.run()
    for chat, blocks in enumerate(wanted):
        assert table.block_tables[0].gpu[chat, : len(blocks)].tolist() == blocks


def test_a_kernel_reads_the_whole_array_it_was_given(card: Card) -> None:
    table = buffer_utils.UvaBackedTensor(8, torch.int32)
    read = []
    for step in range(9):
        table.np[:] = step
        given = table.copy_to_uva()
        card.launch(lambda given=given: read.append(given.tolist()))
    card.run()
    assert read == [[step] * 8 for step in range(9)]


def test_a_card_that_keeps_up_needs_no_new_buffer(card: Card) -> None:
    table = tables()
    for step in range(30):
        give(table, step % 8, [step])
        card.run()
    pools = [table.num_blocks.pool, table.block_tables[0].write_indices]
    assert [pool.max_concurrency for pool in pools] == [3, 3]


def test_growth_is_said_once_a_size(card: Card, monkeypatch) -> None:
    said = []
    monkeypatch.setattr(buffer_utils.logger, "info", lambda text, *a: said.append(text % a))
    pool = buffer_utils.UvaBufferPool((2, 1024), torch.int32)
    for step in range(5):
        pool.copy_to_uva([[step] * 1024] * 2)
        card.launch(lambda: None)
    card.run()
    for step in range(20):
        pool.copy_to_uva([[step] * 1024] * 2)
    assert [text.split(":")[0] for text in said] == [
        "host buffer pool (2, 1024) torch.int32 grew to 4 buffers (0.031 MiB)",
        "host buffer pool (2, 1024) torch.int32 grew to 5 buffers (0.039 MiB)",
    ]


def test_a_card_that_cannot_be_asked_is_an_error(card: Card) -> None:
    table = tables()
    give(table, 0, [7])
    card.asked = False
    with pytest.raises(RuntimeError, match="does not answer"):
        give(table, 1, [8])


@pytest.mark.parametrize("stages, places, slices, buffers", [(3, 8, "30", 13), (5, 4, "30", 11), (3, 8, "0", 4)])
def test_the_places_reach_the_pools(monkeypatch, stages, places, slices, buffers) -> None:
    """The number the runner of any stage gives the pools; the engine's own depth stays the stages."""
    from vllm.v1.worker.gpu import model_runner

    class Told(Exception):
        pass

    def told(number: int) -> None:
        raise Told(number)

    monkeypatch.setattr(model_runner, "set_default_max_concurrency", told)
    monkeypatch.setenv("VLLM_V41_READ_SLICES", slices)
    config = SimpleNamespace(
        max_concurrent_batches=stages, scheduler_config=SimpleNamespace(max_num_seqs=places),
        **dict.fromkeys(("model_config", "cache_config", "compilation_config", "lora_config", "load_config",
                         "parallel_config", "speculative_config", "observability_config")),
    )
    with pytest.raises(Told) as number:
        model_runner.GPUModelRunner(config, torch.device("cpu"))
    assert number.value.args == (buffers,)
