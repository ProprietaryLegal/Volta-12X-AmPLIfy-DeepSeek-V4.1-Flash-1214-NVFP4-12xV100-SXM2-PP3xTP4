#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the V100 expert projections with the serving interpreter, server down."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DMV = "54caa54e76ab20a889000d08a927c3bbf23ef9e49e4a94cbbbb0961c14e3e99e"
FRAGMENTS = "1d895ebb61fe6fb59ebb21b9f67cb276b1279fa1e9884e7ec264bc9a847a66a2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_src", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("build requires CUDA_VISIBLE_DEVICES= (empty)")
    source = args.engine_src / "csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh"
    if hashlib.sha256(source.read_bytes()).hexdigest() != FRAGMENTS:
        raise ValueError(f"serving source digest mismatch: {source}")
    out = args.output.resolve()
    out.mkdir()
    shutil.copyfile(source, out / source.name)
    # Reuse the exact Q5_K unpack, vector loads and MMA from the installed
    # engine without compiling a second copy of its original kernel.
    dmv = source.with_name("gguf_dmv13_x.cuh")
    data = dmv.read_bytes()
    if hashlib.sha256(data).hexdigest() != DMV:
        raise ValueError(f"serving DMV digest mismatch: {dmv}")
    split = data.index(
        b"template <int FMT>\n__device__ __forceinline__ uint32_t x_fold"
    )
    (out / "dmv_load.cuh").write_bytes(data[:split] + b"}  // namespace\n")
    for name in (
        "binding.cpp",
        "tiles.cu",
        "panels.cu",
        "decode.cu",
        "woa.cu",
        "dense.cu",
        "shared.cu",
        "act.cu",
        "fp4.cuh",
        "tiles.h",
    ):
        shutil.copyfile(HERE / name, out / name)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
    os.environ["MAX_JOBS"] = "1"
    from torch.utils.cpp_extension import load

    path = load(
        name="v41tiles",
        sources=[
            str(out / name)
            for name in (
                "tiles.cu",
                "panels.cu",
                "decode.cu",
                "woa.cu",
                "dense.cu",
                "shared.cu",
                "act.cu",
                "binding.cpp",
            )
        ],
        build_directory=str(out),
        extra_cflags=["-O3", "-Werror=return-type", "-fvisibility=hidden"],
        extra_cuda_cflags=[
            "-O3",
            "--diag-error=940",
            "-Xcompiler=-Werror=return-type",
            "-Xptxas=-v",
            "-lineinfo",
            "-Xcompiler=-fvisibility=hidden",
        ],
        is_python_module=False,
        verbose=True,
    )
    library = out / "v41tiles.so"
    if Path(path).resolve() != library:
        raise ValueError(f"unexpected output path: {path}")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    library.with_suffix(".sha256").write_text(digest + "\n")
    print(f"RUN built {library} sha256={digest}")


if __name__ == "__main__":
    main()
