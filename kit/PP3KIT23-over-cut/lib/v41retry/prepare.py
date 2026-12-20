# SPDX-License-Identifier: Apache-2.0
"""Prepare the checked standalone SM70 build in a new scratch directory."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

DMV = "54caa54e76ab20a889000d08a927c3bbf23ef9e49e4a94cbbbb0961c14e3e99e"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    core = args.engine_src / "csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh"
    data = core.read_bytes()
    if hashlib.sha256(data).hexdigest() != DMV:
        raise ValueError(f"Unexpected GGUF layout or MMA helpers in {core}")
    cut = data.index(b"template <int FMT>\n__device__ __forceinline__ uint32_t x_fold")
    args.out.mkdir()
    (args.out / "dmv_load.cuh").write_bytes(data[:cut] + b"}  // namespace\n")
    shutil.copyfile(Path(__file__).with_name("retry.cu"), args.out / "v41retry.cu")


if __name__ == "__main__":
    main()
