# SPDX-License-Identifier: Apache-2.0
"""Replay the 1214 index exchange with peer access on one V100 board.

All four streams must receive their work before any host synchronization.
This test uses four real GPU allocations. The production IPC path is checked
separately by the complete 12-card arm. Never print device identifiers.
"""

from __future__ import annotations

import argparse
import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from vllm.model_executor.kernels import v41k23, v41decode

RANKS = range(4)
FLAGS = 64 * 4 * 4


def equal(value: Tensor, want: Tensor) -> None:
    assert value.shape == want.shape and value.dtype == want.dtype
    assert torch.isfinite(value).all()
    assert torch.equal(
        value.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)
    )


def sync() -> None:
    for i in RANKS:
        torch.cuda.synchronize(i)


@dataclass(frozen=True)
class Rank:
    rank: int
    stream: torch.cuda.Stream
    bank: Tensor
    epochs: Tensor
    q: Tensor
    w: Tensor
    keys: Tensor
    positions: Tensor
    counts: Tensor
    old_counts: Tensor
    reference: Tensor

    def use(self) -> None:
        torch.cuda.set_device(self.rank)
        torch.cuda.set_stream(self.stream)

    def scratch(self) -> Tensor:
        return self.bank[FLAGS:].view(torch.half)

    def partial(self) -> Tensor:
        return self.scratch()[: self.reference.numel()].view_as(self.reference)

    def result(self) -> Tensor:
        return self.scratch()[-self.reference.numel() :].view_as(self.reference)


def streams() -> list[torch.cuda.Stream]:
    if (
        not __debug__
        or torch.cuda.device_count() != 4
        or os.environ["CUDA_MODULE_LOADING"] != "EAGER"
    ):
        raise RuntimeError("Need four V100s, eager module loading and assertions")
    rt = ctypes.CDLL(str(Path(os.environ["CUDA_HOME"]) / "lib64/libcudart.so"))
    ss = [torch.cuda.Stream(i) for i in RANKS]
    for i in RANKS:
        torch.cuda.set_device(i)
        torch.cuda.set_stream(ss[i])
        assert torch.cuda.get_device_capability(i) == (7, 0)
        for j in RANKS:
            if i != j:
                assert torch.cuda.can_device_access_peer(i, j)
                error = rt.cudaDeviceEnablePeerAccess(j, 0)
                if error:
                    raise RuntimeError(f"CUDA peer enable {i}->{j}: {error}")
    return ss


class Capture:
    def __init__(
        self,
        source: Path,
        layer: int,
        ss: list[torch.cuda.Stream],
        *,
        wide: bool = False,
    ):
        d = torch.load(
            source / f"decode-{layer}.pt", map_location="cpu", weights_only=True
        )
        self.layer = layer
        self.cap = int(d["capacity"])
        self.ratio = int(d["ratio"])
        self.width = 524296 if wide else int(d["width"])
        self.small = 81920 if self.ratio == 2 else 40960
        self.pos = d["pos"]
        self.live = (int(self.pos[-1]) + 1) // self.ratio
        self.captured = d["partial"]
        assert self.ratio in (1, 2)
        assert d["keys"].shape == (self.live, 68)
        assert self.cap <= self.width <= 524296 and self.width % 8 == 0
        # Capacity boundaries tile only captured keys. Rank zero uses
        # every original row, the others permute the actual captured rows
        # to exercise different partial sums and rank order.
        keys = (
            d["keys"]
            .repeat((self.cap + self.live - 1) // self.live, 1)[: self.cap]
            .contiguous()
        )
        self.ranks: list[Rank] = []
        for i in RANKS:
            torch.cuda.set_device(i)
            torch.cuda.set_stream(ss[i])
            self.ranks.append(
                Rank(
                    i,
                    ss[i],
                    torch.zeros(
                        FLAGS + 14 * self.width * 2, dtype=torch.uint8, device=i
                    ),
                    torch.zeros(64, dtype=torch.int32, device=i),
                    d["q"].view(6, 8, 128).roll(i, 0).view(48, 128).cuda(),
                    d["w"].view(6, 8).roll(i, 0).view(48).cuda(),
                    keys.cuda(),
                    self.pos.cuda(),
                    torch.zeros(4, dtype=torch.int64, device=i),
                    torch.zeros(4, dtype=torch.int64, device=i),
                    torch.empty((6, self.width), dtype=torch.half, device=i),
                )
            )
        self.ptrs = tuple(r.bank.data_ptr() for r in self.ranks)
        sync()

    def apply(self, r: Rank, new: bool) -> None:
        if new:
            torch.ops.v41decode.score_push6(
                r.bank,
                *self.ptrs,
                r.rank,
                r.epochs,
                self.width,
                r.q,
                r.w,
                r.keys,
                r.positions,
                self.ratio,
                r.counts,
            )
        else:
            torch.ops.v41k23.score6(
                r.partial(), r.q, r.w, r.keys, r.positions, self.ratio, r.old_counts
            )
            torch.ops.v41k.index_reduce_live(
                r.reference,
                *self.ptrs,
                r.rank,
                r.epochs,
                r.positions,
                self.ratio,
                self.cap,
            )

    def graph(self, new: bool, n: int = 1) -> list[torch.cuda.CUDAGraph]:
        gs = []
        for r in self.ranks:
            r.use()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=r.stream):
                for _ in range(n):
                    self.apply(r, new)
            gs.append(g)
        return gs

    def play(self, gs: list[torch.cuda.CUDAGraph]) -> None:
        for r, g in zip(self.ranks, gs, strict=True):
            r.use()
            g.replay()

    def batch(self, new: bool) -> None:
        for r in self.ranks:
            r.use()
            self.apply(r, new)
        sync()

    def inspect(self, r: Rank, prev: list[Tensor], n: int, epoch: int) -> None:
        pitch = (self.width + 511) // 512 * 512
        if n <= self.small:
            start = 8 * self.width - 6 * self.small if epoch % 2 else 0
            actual = r.scratch()[start : start + 6 * self.small].view(6, self.small)
            equal(actual[:, :n].cpu(), prev[r.rank])
            assert actual[:, n:].isnan().all()
        else:
            # Source j writes each of this owner's 128-column ranges
            # into slot j, in ascending order of the column groups.
            start = 8 * self.width - 6 * pitch if epoch % 2 else 0
            data = r.scratch()[start : start + 6 * pitch].view(6, -1, 4, 128)
            selected = torch.arange(n) // 128 % 4 == r.rank
            for j in RANKS:
                expected = prev[j][:, selected]
                actual = data[:, :, j].reshape(6, -1)
                equal(actual[:, : expected.size(1)].cpu(), expected)
                assert actual[:, expected.size(1) :].isnan().all()

    def check(self, n: int, gs: list[torch.cuda.CUDAGraph] | None = None) -> None:
        assert 0 <= n <= self.cap
        p = (
            self.pos
            if n == self.live
            else (torch.arange(6) + n * self.ratio - 6).clamp_min(-1)
        )
        for r in self.ranks:
            r.use()
            r.positions.copy_(p)
            r.partial().fill_(float("nan"))
            r.reference.fill_(float("nan"))
            r.old_counts.zero_()
        sync()
        self.batch(False)
        prev = [r.partial()[:, :n].cpu() for r in self.ranks]
        if n == self.live:
            equal(prev[0], self.captured)
        expected = prev[0].float()
        for i in (1, 2, 3):
            expected += prev[i].float()
        expected = expected.half()
        epoch = int(self.ranks[0].epochs[0])
        for r in self.ranks:
            r.use()
            equal(r.reference[:, :n].cpu(), expected)
            r.scratch().fill_(float("nan"))
            r.counts.zero_()
            assert (r.epochs == epoch).all()
        sync()
        if gs is None:
            self.batch(True)
        else:
            self.play(gs)
            sync()
        for r in self.ranks:
            r.use()
            equal(r.result()[:, :n], r.reference[:, :n])
            assert r.result()[:, n:].isnan().all()
            equal(r.counts, r.old_counts)
            assert r.counts[2:].tolist() == [int(n > 0), 6 * n]
            delta = 1 if n <= self.small else 2
            assert ((r.epochs.to(torch.int64) - epoch - delta) % (1 << 32) == 0).all()
            self.inspect(r, prev, n, epoch)
        print("EXACT", self.layer, n, self.width, "graph", gs is not None, flush=True)

    def transitions(self) -> None:
        # Exercise both changes of layout and unsigned wrap without
        # host intervention or a different graph for each live length.
        lengths = [
            self.small,
            self.small + 1,
            self.small - 1,
            self.cap,
            1,
            self.live,
            0,
            127,
            512,
            self.small,
            self.cap,
        ]
        expected = []
        for n in lengths:
            self.check(n)
            expected.append([r.reference[:, :n].clone() for r in self.ranks])
        sync()
        # Queue the sequence on each card without a host join or switch
        # of streams between lengths. Copy each result before it is reused.
        graphs: list[torch.cuda.CUDAGraph] = []
        snapshots: list[list[Tensor]] = []
        inputs: list[list[Tensor]] = []  # retain graph inputs until replay finishes
        for r in self.ranks:
            r.use()
            pos = [
                (torch.arange(6) + n * self.ratio - 6).clamp_min(-1).cuda()
                for n in lengths
            ]
            out = [torch.empty_like(r.result()) for _ in lengths]
            snapshots.append(out)
            inputs.append(pos)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=r.stream):
                for value, target in zip(pos, out, strict=True):
                    r.positions.copy_(value)
                    r.result().fill_(float("nan"))
                    self.apply(r, True)
                    target.copy_(r.result())
            graphs.append(g)
            r.epochs.fill_(-2)
            r.bank[:FLAGS].view(torch.int32).fill_(-2)
        sync()
        self.play(graphs)
        sync()
        for r, out in zip(self.ranks, snapshots, strict=True):
            r.use()
            for n, result, want in zip(lengths, out, expected, strict=True):
                equal(result[:, :n], want[r.rank])
                assert result[:, n:].isnan().all()
            assert (r.epochs == -2 + sum(1 + (n > self.small) for n in lengths)).all()
        sync()
        print("EXACT queued changes of layout and epoch wrap", self.layer, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("mode", choices=("edges", "race", "graph"))
    a = p.parse_args()
    torch.ops.load_library(os.environ["VLLM_V41K_LIB"])
    v41k23.load()
    v41decode.load()
    ss = streams()
    for layer in (2, 20):
        c = Capture(a.source, layer, ss)
        if a.mode == "edges":
            for n in dict.fromkeys((0, 1, 40960, 40961, c.small, c.small + 1, c.cap)):
                c.check(n)
        elif a.mode == "race":
            for n in (1, 10241, c.small + 1):
                c.check(n)
        else:
            c.check(1)
            gs = c.graph(True)
            for n in (
                0,
                1,
                31,
                32,
                33,
                63,
                64,
                65,
                127,
                128,
                129,
                255,
                511,
                512,
                513,
                c.small - 1,
                c.small,
                c.small + 1,
                c.live,
                c.cap,
            ):
                c.check(n, gs)
            c.transitions()
    if a.mode != "race":
        mixed = Capture(a.source, 2, ss, wide=True)
        for n in (1, mixed.live, mixed.cap):
            mixed.check(n)
    sync()


if __name__ == "__main__":
    main()
