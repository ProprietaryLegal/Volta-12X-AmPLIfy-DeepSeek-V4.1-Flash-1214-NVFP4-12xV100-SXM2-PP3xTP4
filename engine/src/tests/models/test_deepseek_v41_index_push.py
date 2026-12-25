# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PUSH on CPU: the block loop of index_fuse.select on four threads as four cards.

The kernels are stood in for: today's tile sum adds the four cards' partials in
the order of cross_device_reduce_2stage, and the push hands a card its own rows
of the same sum. What is tested is the loop: which blocks go which way, whose
rows a card picks from, and that the gathered indices are today's. The kernels
themselves are proven on a board, not here.
"""

import hashlib
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import distributed, envs
from vllm.model_executor.kernels import v41_index_long
from vllm.model_executor.kernels.v41_index_long import IndexLong
from vllm.model_executor.kernels.v41_index_push import IndexPush
from vllm.models.deepseek_v41 import index_fuse

CARDS = 4


def tile_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    """Quarter p of a tile starts at card p; FP32, rounded once to FP16."""
    flat = [p.reshape(-1).float() for p in parts]
    packs = flat[0].numel() // 8
    first = torch.clamp(torch.arange(packs) // (packs // CARDS), max=3).repeat_interleave(8)
    stacked = torch.stack(flat)
    total = stacked.gather(0, first[None])[0]
    for k in range(1, CARDS):
        total = total + stacked.gather(0, ((first + k) % CARDS)[None])[0]
    return total.half().view_as(parts[0])


ORDERS = [(2, 3), (3, 2), (1, 3), (3, 1), (1, 2), (2, 1), (0, 3), (3, 0), (0, 2), (2, 0), (0, 1), (1, 0)]  # third and fourth card


def nccl_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    """12 channels of whole 4,096 numbers, each in four pieces; FP16, rounded after every step."""
    flat = [p.reshape(-1) for p in parts]
    n = len(flat[0])
    channel = -(-n // 49152) * 4096
    out = []
    for c in range(12):
        a, b = c * channel, min((c + 1) * channel, n)
        size = -(-(b - a) // 32) * 8
        for k in range(4):
            third, fourth = ORDERS[(c * 4 + k) % 12]
            s = slice(a + k * size, min(a + (k + 1) * size, b))
            first, second = [flat[i][s] for i in range(CARDS) if i not in (third, fourth)]
            out.append(first + second + flat[third][s] + flat[fourth][s])
    return torch.cat(out).view_as(parts[0])


class Board:
    def __init__(self) -> None:
        self.meet = threading.Barrier(CARDS, timeout=30)
        self.held: list = [None] * CARDS
        self.rank = threading.local()

    def trade(self, mine):
        self.held[self.rank.value] = mine
        self.meet.wait()
        got = list(self.held)
        self.meet.wait()
        return got

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        parts = self.trade(x)
        # as the engine routes them (CustomAllreduce.capabilities.reduce): 8 MiB and more, and sizes that are no whole units of 16 bytes, go to NCCL
        return (nccl_sum if x.numel() * 2 >= 8 << 20 or x.numel() % 8 else tile_sum)(parts)

    def all_gather(self, out: torch.Tensor, local: torch.Tensor) -> None:
        out.copy_(torch.cat([t.clone() for t in self.trade(local.clone())]))
        self.meet.wait()


def scorer(out, q, weights, keys, live):
    s = (q.float() @ keys.float().T).half().clamp_(min=0)
    out.copy_((s * weights[:, :, None]).sum(1, dtype=torch.float32).half())
    out[:, live:] = 0


def topk(out, scores, positions, valid, ratio, k):
    for r in range(len(out)):
        n = int((positions[r] + 1) // ratio) if valid[r] else 0
        best = scores[r, :n].float().sort(descending=True, stable=True).indices[:k].sort().values.int()
        out[r] = -1
        out[r, : len(best)] = best


class StandIn(IndexPush):
    """own_scores without the kernels; takes() and compare() are the real ones."""

    def __init__(self, board: Board, rank: int, check: bool, spoil: bool = False) -> None:
        self.board, self.rank, self.check, self.spoil = board, rank, check, spoil
        self.largest_sum, self.call, self.blocks, self.long = 8 << 20, 0, [], None

    def own_scores(self, q, weights, keys, live, tile):
        part = torch.empty(len(q), len(keys), dtype=torch.float16)
        scorer(part, q, weights, keys, live)
        parts = self.board.trade(part)
        self.blocks.append(len(q))
        self.call += 1
        own = torch.cat([tile_sum([p[a : a + tile] for p in parts]) for a in range(0, len(q), tile)]).chunk(CARDS)[self.rank].clone()
        if self.spoil and self.rank == 2:
            own.view(torch.int16)[3, 5] ^= 1
        return own


class LongStandIn(IndexLong):
    """own_scores and meet() without the kernels; which blocks, which rows and which picks are the real select()."""

    def __init__(self, push: StandIn) -> None:
        self.push, self.check = push, push.check
        board = push.board
        self.comm = SimpleNamespace(all_gather=lambda out, local: board.all_gather(out.view(-1, out.shape[-1]), local))
        self.met = 0

    def meet(self) -> None:
        self.met += 1

    def own_scores(self, out, q, weights, keys, live):
        part = torch.empty(len(q), len(keys), dtype=torch.float16)
        scorer(part, q, weights, keys, live)
        parts = self.push.board.trade(part)
        self.push.blocks.append(len(q))
        self.push.call += 1
        full = torch.cat([(nccl_sum if t[0].numel() * 2 >= 8 << 20 else tile_sum)(list(t)) for t in zip(*(p.split(32) for p in parts))])
        out[:, : len(keys)] = full.chunk(CARDS)[self.push.rank]
        out[:, len(keys) :] = float("nan")  # an odd width's last column: nobody may read it
        if self.push.spoil and self.push.rank == 2:
            out.view(torch.int16)[3, 5] ^= 1


def run(monkeypatch, tokens, push, check=False, spoil=False, width=8194, long=False, block=9):
    board, results, blocks, errors = Board(), [None] * CARDS, [None] * CARDS, [None] * CARDS
    g = torch.Generator().manual_seed(tokens)
    keys = (torch.randn(width, 128, generator=g) * 0.1).half()
    chunks = [((torch.randn(tokens, 8, 128, generator=g) * 0.1).half(), torch.rand(tokens, 8, generator=g).half()) for _ in range(CARDS)]
    positions, valid = torch.arange(width - tokens, width), torch.ones(tokens, dtype=torch.bool)
    valid[7] = False
    monkeypatch.setattr(envs, "VLLM_V41_INDEX_ROWS", True, raising=False)
    monkeypatch.setattr(
        distributed, "get_tp_group",
        lambda: SimpleNamespace(device_communicator=SimpleNamespace(
            pynccl_comm=SimpleNamespace(disabled=False, world_size=CARDS, rank=board.rank.value, all_gather=board.all_gather))),
    )

    def card(rank):
        board.rank.value = rank
        try:
            p = StandIn(board, rank, check, spoil) if push else None
            if long:
                p.long = LongStandIn(p)
            results[rank] = index_fuse.select(
                *chunks[rank], keys, width, positions, valid, 1, board.all_reduce,
                top_k=512, tile=32, budget=32 * block * width * 2, scorer=scorer, index_topk=topk, push=p,
            )
            blocks[rank] = p.blocks if push else None
        except Exception as e:  # noqa: BLE001  handed to the test's own thread
            errors[rank] = e
            board.meet.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(CARDS)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results, blocks, errors


@pytest.mark.parametrize("tokens", [288, 572, 548])
def test_same_indices_on_all_cards(monkeypatch, tokens):
    today, _, errors = run(monkeypatch, tokens, push=False)
    assert errors == [None] * CARDS
    pushed, blocks, errors = run(monkeypatch, tokens, push=True)
    assert errors == [None] * CARDS
    # 288-row blocks; a last block under 256 rows is not split today and goes today's way
    want = [n for n in (288, tokens - 288) if n >= 256]
    assert blocks == [want] * CARDS
    assert all(torch.equal(t, today[0]) for t in today + pushed)


def test_check_mode(monkeypatch):
    results, _, errors = run(monkeypatch, 288, push=True, check=True)
    assert errors == [None] * CARDS and all(torch.equal(r, results[0]) for r in results)
    _, _, errors = run(monkeypatch, 288, push=True, check=True, spoil=True)
    assert "1 of" in str(errors[2]) and "differ from today's sum" in str(errors[2])


# 156 and 188 rows: the last tile of 28 rows is under 8 MiB at 131,074 keys and over it at 150,000. 141: 13 rows are left to today's way.
@pytest.mark.parametrize(("tokens", "width", "want"), [(156, 131074, [64, 64]), (188, 150000, [64, 64, 60]), (141, 131073, [64, 64])])
def test_long_texts_same_indices_on_all_cards(monkeypatch, tokens, width, want):
    today, _, errors = run(monkeypatch, tokens, push=False, width=width, block=2)
    assert errors == [None] * CARDS
    pushed, blocks, errors = run(monkeypatch, tokens, push=True, width=width, long=True, block=2)
    assert errors == [None] * CARDS
    assert blocks == [[n for n in want if n >= 32]] * CARDS
    assert all(torch.equal(t, today[0]) for t in today + pushed)


def test_long_check_mode_sees_one_wrong_word(monkeypatch):
    _, _, errors = run(monkeypatch, 128, push=True, check=True, spoil=True, width=131073, long=True, block=2)
    assert "1 of" in str(errors[2]) and "differ from today's sum" in str(errors[2])


def test_long_blocks_and_groups():
    # 4,092 rows at 164,000 keys: 192-row blocks, the last of 60 rows; four blocks' quarters are as many scores as one block today
    parts = v41_index_long.blocks(4092, 164000, 192)
    assert parts[0] == (0, 192) and parts[-1] == (4032, 4092) and len(parts) == 22
    grouped = v41_index_long.groups(parts, 164000)
    assert [len(g) for g in grouped] == [4, 4, 4, 4, 4, 2] and [p for g in grouped for p in g] == parts
    assert v41_index_long.blocks(877, 164001, 192)[-1] == (768, 864)  # 13 rows left
    assert v41_index_long.blocks(196, 164000, 192) == [(0, 192)]  # four rows are no block
    assert v41_index_long.blocks(4092, 164001, 192)[-1] == (4032, 4064)  # odd: 28 rows are no whole units of 16 bytes
    assert all(sum(b - a for a, b in g) // 4 * 524288 <= 32 << 20 for g in v41_index_long.groups(v41_index_long.blocks(4092, 524288, 64), 524288))


def test_long_needs_the_learned_orders():
    group = SimpleNamespace(device_communicator=SimpleNamespace(rows_exchange=None, pynccl_comm=SimpleNamespace(disabled=False, world_size=4)))
    with pytest.raises(ValueError, match="VLLM_V41_ROWS_EXCHANGE"):
        v41_index_long.attach(StandIn(Board(), 0, False), group, False)


def test_only_what_the_order_covers():
    push = StandIn(Board(), 0, False)
    assert push.takes(512, 65536, 32) and push.takes(256, 131070, 32) and push.takes(1024, 8192, 256)
    assert not push.takes(252, 65536, 32)  # not split today
    assert not push.takes(510, 65536, 32)  # rows no multiple of four
    assert not push.takes(256, 131072, 32)  # an 8 MiB tile goes through NCCL, another order
    assert not push.takes(512, 65535, 32)
    assert not push.takes(1024, 65536, 32)  # over 64 MiB of partials


def test_set_up_inside_the_models_device_context(monkeypatch, tmp_path):
    """The runner builds the model under ``with torch.device("cuda")``. The status word was born on the card and could not be pinned: every rank died
    while loading. All of start() runs here under another default device than the CPU; only the driver, the library and the other cards are stood in for."""
    from vllm.distributed.device_communicators import custom_all_reduce
    from vllm.model_executor.kernels import v41_index_push as ip
    from vllm.model_executor.layers.quantization import gguf_shared_prefill

    size = 4096
    memory = np.full(size, 7, np.uint8)
    library = tmp_path / "v41pf23_index.so"
    library.write_bytes(b"library")
    library.with_suffix(".sha256").write_text(hashlib.sha256(b"library").hexdigest() + "\n")

    class Library:
        def __init__(self):
            self.v41pf23_push, self.v41pf23_take = SimpleNamespace(), SimpleNamespace()
            self.v41pf23_box_bytes = type("F", (), {"__call__": lambda _: size})()

    def pin(tensor):
        if tensor.device.type != "cpu":
            raise RuntimeError(f"cannot pin a tensor on {tensor.device}")
        return tensor

    met = []
    comm = SimpleNamespace(disabled=False, fully_connected=True, capabilities=SimpleNamespace(dispatch_max_size=1 << 20))
    group = SimpleNamespace(
        world_size=4, rank_in_group=2, cpu_group=None, device_communicator=SimpleNamespace(ca_comm=comm), barrier=lambda: met.append(int(memory.max()))
    )
    monkeypatch.setattr(custom_all_reduce.CustomAllreduce, "create_shared_buffer", staticmethod(lambda n, g: [256, 512, 768, 1024]))
    monkeypatch.setattr(gguf_shared_prefill, "_DeviceView", lambda pointer, shape, kind: memory)
    monkeypatch.setattr(ip, "_LIBRARY", library)
    monkeypatch.setattr(ip, "_ACTIVE", None)
    monkeypatch.setattr(ip.ct, "CDLL", lambda path: Library())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(envs, "VLLM_V41_INDEX_PUSH", "1", raising=False)
    monkeypatch.setattr(envs, "VLLM_V41_INDEX_ROWS", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_V41_INDEX_OVERLAP", "0", raising=False)
    with torch.device("meta"):
        ip.start(group, torch.device("cpu"))
    push = ip.active()
    assert met == [0], "the box is cleared before anyone may write into it"
    assert push.rank == 2 and list(push.boxes) == [256, 512, 768, 1024] and push.largest_sum == 1 << 20
    assert push.status.device.type == "cpu" and push.status.tolist() == [0]
