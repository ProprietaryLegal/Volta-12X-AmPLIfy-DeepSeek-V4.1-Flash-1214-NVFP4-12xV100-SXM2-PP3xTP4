# SPDX-License-Identifier: Apache-2.0
"""Run the engine's packed selection in four separate worker processes.

The control is kit 23's score6, rank-ordered live reduction and wide
selection. Require every ordered position on every card. No output data
or device IDs leave the processes. Use after the sanitizer checks.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, source: Path, url: str, enabled: bool) -> None:
    torch.cuda.set_device(rank)
    assert torch.cuda.device_count() == 4
    assert torch.cuda.get_device_capability(rank) == (7, 0)
    from vllm.distributed.parallel_state import init_world_group
    from vllm.model_executor.kernels import v41k23
    from vllm.models.deepseek_v41 import attention_ops as ops
    from vllm.models.deepseek_v41.kv_store import V41IndexBank

    assert ops._SCORE_PUSH6 is enabled
    assert ops._cuda_index_scores() and ops._INDEX_TILED
    v41k23.load()
    dist.init_process_group("gloo", init_method=url, world_size=4, rank=rank)
    group = init_world_group(list(range(4)), rank, "gloo")
    device = torch.device("cuda", rank)
    stream = torch.cuda.Stream(device)
    torch.cuda.set_stream(stream)
    # Keep one shared bank as the real store does, including calls on
    # the half-width index that leave the back of each row untouched.
    bank = V41IndexBank(524289, device, group)
    assert hasattr(bank, "result6") is enabled
    assert bank.rank == rank
    assert bank.own.numel() == 1024 + (14 if enabled else 8) * 524296 * 2
    for layer in (2, 20):
        d = torch.load(
            source / f"decode-{layer}.pt", weights_only=True, map_location="cpu"
        )
        pos = d["pos"].cuda()
        valid = pos >= 0
        assert valid.all()
        ratio = int(d["ratio"])
        cap = int(d["capacity"])
        live = len(d["keys"])
        q = d["q"].view(6, 8, 128).roll(rank, 0).cuda()
        w = d["w"].view(6, 8).roll(rank, 0).cuda()
        keys = d["keys"].repeat((cap + live - 1) // live, 1)[:cap].cuda()
        counts = torch.zeros(4, dtype=torch.int64, device=device)
        scratch = torch.empty((6, 1552), dtype=torch.int32, device=device)
        want = torch.empty((6, 512), dtype=torch.int32, device=device)
        scores = torch.empty_like(bank.partial[:6])

        select = partial(
            ops.select_packed_positions,
            q,
            w,
            keys,
            pos,
            valid,
            ratio,
            group.all_reduce,
            bank=bank,
        )
        select()
        stream.synchronize()
        group.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            result = select()
        boundary = 81920 if ratio == 2 else 40960
        for n in (live, 512, boundary, boundary + 1, cap):
            pos.copy_(d["pos"] if n == live else torch.arange(6) + n * ratio - 6)
            bank.partial.fill_(float("nan"))
            scores.fill_(float("nan"))
            torch.ops.v41k23.score6(
                bank.partial[:6], q.view(48, 128), w.view(48), keys, pos, ratio, counts
            )
            torch.ops.v41k.index_reduce_live(
                scores, *bank.pointers, rank, bank.epochs, pos, ratio, cap
            )
            torch.ops.v41k23.index_select_wide(
                scores[:, :cap], pos, valid, want, scratch, ratio
            )
            stream.synchronize()
            group.barrier()
            if rank == 0 and n == live:
                assert torch.equal(
                    bank.partial[:6, :n].cpu().view(torch.uint8),
                    d["partial"].contiguous().view(torch.uint8),
                )
            before = int(bank.epochs[0])
            bank.own[1024:].view(torch.half).fill_(float("nan"))
            result.fill_(-2)
            stream.synchronize()
            group.barrier()
            g.replay()
            stream.synchronize()
            assert torch.equal(result, want)
            assert (bank.epochs == before + 1 + int(enabled and n > boundary)).all()
            if enabled:
                assert torch.equal(
                    bank.result6[:, :n].view(torch.uint8),
                    scores[:, :n].view(torch.uint8),
                )
                assert bank.result6[:, n:].isnan().all()
            group.barrier()
            if rank == 0:
                print("EXACT IPC", layer, n, "ordered 512", flush=True)
        del g
    stream.synchronize()
    group.barrier()
    group.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mode", choices=("kit23", "stripe"))
    args = parser.parse_args()
    if not __debug__ or os.environ["CUDA_MODULE_LOADING"] != "EAGER":
        raise RuntimeError("Need eager CUDA modules and assertions")
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(
            worker,
            args=(args.source, (Path(folder) / "ipc").as_uri(), args.mode == "stripe"),
            nprocs=4,
        )
