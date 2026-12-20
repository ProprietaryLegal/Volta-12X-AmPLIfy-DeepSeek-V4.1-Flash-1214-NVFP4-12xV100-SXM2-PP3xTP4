# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual 1214 sharing state on CPU without decoding a request."""

import importlib.util
import sys
from pathlib import Path

import torch


def main(module: Path, capture: Path) -> None:
    spec = importlib.util.spec_from_file_location("keys_share", module)
    if spec is None or spec.loader is None:
        raise ImportError(module)
    share = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = share
    spec.loader.exec_module(share)
    data = torch.load(capture, mmap=True, map_location="cpu", weights_only=True)
    idx = data["topk"]
    assert idx.shape == (6, 512) and share.ENABLED and __debug__
    bank = share.buffers(8, torch.device("cpu"))
    assert bank is not None
    bank.filled()
    row, tiled = share.Layout.ROW, share.Layout.TILE16
    for kind, expected in (
        (row, 640),
        (row, 128),
        (tiled, 640),
        (tiled, 128),
        (row, 640),
    ):
        keys, unused, n = bank.plan(idx, 6, 640, 128, layout=kind)
        assert n == expected
        assert keys.data_ptr() == bank.keys.data_ptr()
        assert unused.data_ptr() == bank.unused.data_ptr()
    assert bank.plan(idx, 6, 640, 128)[2] == 128
    assert bank.plan(idx, 5, 640, 128)[2] == 640
    assert bank.plan(idx, 6, 640, 128)[2] == 640
    assert bank.plan(idx.clone(), 6, 640, 128)[2] == 640
    bank.filled()
    assert bank.plan(idx, 6, 640, 128, layout=tiled)[2] == 640
    assert bank.plan(idx, 6, 640, 128, layout=tiled)[2] == 128
    bank.filled()
    assert bank.plan(idx, 6, 640, 128, layout=tiled)[2] == 640
    print("PASS full/window gather, generation, layout, tensor identity and rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
