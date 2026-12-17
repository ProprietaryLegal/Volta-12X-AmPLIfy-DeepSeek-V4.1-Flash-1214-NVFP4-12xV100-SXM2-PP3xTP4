# SPDX-License-Identifier: Apache-2.0
"""Replay actual 1214 boundary states, including ragged sizes and maximal scratch."""
import argparse
from collections.abc import Callable
from pathlib import Path

import torch

from vllm.model_executor.kernels import v41k23
from vllm.model_executor.kernels.mhc import deepseek_v41_fused as hc
from vllm.model_executor.kernels.mhc import deepseek_v41_regs as regs
from vllm.models.deepseek_v41 import index_topk as top

Outputs = tuple[torch.Tensor, ...]


def repeat_rows(t: torch.Tensor, n: int) -> torch.Tensor:
    # Reach the allocator limit with additional real rows from the same call.
    return t.repeat((n + len(t) - 1) // len(t), *([1] * (t.ndim - 1)))[:n]


def compare(call: Callable[[], Outputs], gold: Outputs) -> None:
    def check(result: Outputs) -> None:
        for actual, expected in zip(result, gold, strict=True):
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    check(call())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = call()
    for dst in captured:
        dst.fill_(float("nan") if dst.is_floating_point() else -7)
    graph.replay()
    check(captured)


def transition(path: Path, short: bool, edges: bool) -> None:
    case = torch.load(path, map_location="cpu", weights_only=True)
    fixed = [case[k].cuda() for k in ("norm", "fn", "scale", "base")]
    rows = (6,) if short else (
        (30, 64, 65, 1024, 4096) if edges
        else (30, 31, 36, 63, 64, 65, 1023, 1024, 1025, len(case["x"]), 4096)
    )
    for n in dict.fromkeys(rows):
        def data(key: str) -> torch.Tensor:
            return repeat_rows(case[key], n).cuda()

        src = data("residual")
        x = torch.empty_like(src)
        inputs = [data(k) for k in ("y", "post", "comb", "collapse")]
        gold = tuple(data(k) for k in ("mixed", "x", "pre", "after_post", "after_comb"))

        def call() -> Outputs:
            x.copy_(src)
            out, mix = hc.hc_transition(x, *inputs, *fixed)
            assert mix is not None
            return x, out, *mix

        if short:
            for parts, finish in [(False, False), (True, False), (False, True), (True, True)]:
                hc._HC6_PARTS, hc._HC6_FINISH = parts, finish
                compare(call, gold)
        else:
            for project, mix in [(False, False), (True, False), (False, True), (True, True)]:
                regs._HC_PREFILL_PROJECT, regs._HC_PREFILL_MIX = project, mix
                compare(call, gold)

            # Check the partials themselves, including signed zeros. A final
            # rounded mixed output alone would not catch every arithmetic change.
            dots = src.new_empty((n, 20, 24))
            squares = src.new_empty((n, 20))
            regs._coefficient_partials(gold[0], fixed[1], dots, squares)
            expected = dots.clone(), squares.clone()

            def project_only() -> Outputs:
                torch.ops.v41k23.hc_project(gold[0], fixed[1], dots, squares)
                return dots, squares

            compare(project_only, expected)
        print("EXACT transition", path.stem, n, flush=True)


def cpu_select(scores: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    # Signed half bit order, including signed zero. Ties favor lower positions.
    bits = scores.view(torch.int16).int() & 65535
    ordered = torch.where(bits >= 32768, 65535 - bits, bits | 32768)
    out = torch.full((6, 512), -1, dtype=torch.int32)
    for i, n in enumerate(lengths):
        keep = torch.argsort(ordered[i, :n], descending=True, stable=True)[:512]
        out[i, :len(keep)] = keep.sort().values
    return out


def selection(path: Path, edges: bool) -> None:
    case = torch.load(path, map_location="cpu", weights_only=True)
    width, stride, ratio = (int(case[k]) for k in ("width", "stride", "ratio"))
    pos, valid, scores = (case[k] for k in ("pos", "valid", "scores"))
    assert scores.isfinite().all() and len(scores) == 6
    n = ((pos + 1) // ratio) * valid
    assert max(n) <= scores.size(1)
    assert torch.equal(cpu_select(scores, n.tolist()), case["idx"])
    raw = torch.full((6, stride), float("nan"), device="cuda", dtype=torch.half)
    raw[:, :scores.size(1)].copy_(scores)
    output = torch.empty((6, 512), device="cuda", dtype=torch.int32)
    positions, active = pos.cuda(), valid.cuda()

    def run(cap: int, result: torch.Tensor) -> None:
        def call() -> Outputs:
            top.index_topk_parallel(output, raw[:, :cap], positions, active, ratio)
            return (output,)

        for enabled, wide in ((False, False), (True, False), (False, True), (True, True)):
            top._INDEX_SELECT = enabled
            top._INDEX_SELECT_WIDE = wide
            compare(call, (result,))

    caps = [1, 513, width]
    if not edges:
        caps += [511, 512, 1023, 1024, 1025, 32767, 32768, 32769, 65535, 65536, 65537]
    for cap in caps:
        run(cap, cpu_select(scores, n.clamp(max=cap).tolist()).cuda())
    # Exercise every counter in the last segment with ties across segment boundaries.
    all_scores = repeat_rows(scores.T, width).T.contiguous()
    raw[:, :width].copy_(all_scores)
    positions.fill_(width * ratio - 1)
    active[0] = False
    active[1:] = True
    run(width, cpu_select(all_scores, [0] + [width] * 5).cuda())
    print("EXACT selection", path.parent.name, path.stem, width, stride, ratio, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=("hc", "index"))
    parser.add_argument("--edges", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (7, 0)
    assert hc._V3 and not hc._FUSE_TRANSITION and hc._MHC_PREFILL and top.SEG == 1024
    assert hc._HC6_PARTS and hc._HC6_FINISH and regs._HC_PREFILL_MIX and top._INDEX_SELECT
    assert top._INDEX_SELECT_WIDE
    assert regs._HC_PREFILL_PROJECT
    v41k23.load()
    torch.set_num_threads(1)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        if args.part == "hc":
            for layer in ([5] if args.edges else [0, 5, 15, 29]):
                transition(args.root / "dtap-captures" / f"dec-{layer}.pt", True, args.edges)
                transition(args.root / "itap-captures" / f"hc-{layer}.pt", False, args.edges)
        else:
            for capture in (["ltap"] if args.edges else ["itap", "ltap"]):
                for layer in ([2, 20] if args.edges else [2, 8, 14, 20, 24, 28, 32, 36]):
                    selection(args.root / f"{capture}-captures" / f"index-{layer}.pt", args.edges)
    stream.synchronize()


if __name__ == "__main__":
    main()
