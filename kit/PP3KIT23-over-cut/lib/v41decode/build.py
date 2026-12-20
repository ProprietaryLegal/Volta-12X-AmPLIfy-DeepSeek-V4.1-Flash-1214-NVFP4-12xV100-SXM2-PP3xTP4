# SPDX-License-Identifier: Apache-2.0
"""Build the V100 six-row operators with the serving interpreter, server down."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("build requires CUDA_VISIBLE_DEVICES= (empty)")
    out = args.output.resolve()
    out.mkdir()
    sources = ("tiles.cu", "score.cu", "binding.cpp")
    for name in (*sources, "decode.h", "score_layout.h"):
        shutil.copyfile(HERE / name, out / name)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
    os.environ["MAX_JOBS"] = "1"
    from torch.utils.cpp_extension import load

    path = load(
        name="v41decode_ops",
        sources=[str(out / name) for name in sources],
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
    library = out / "v41decode_ops.so"
    if Path(path).resolve() != library:
        raise ValueError(f"unexpected output path: {path}")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    library.with_suffix(".sha256").write_text(digest + "\n")
    print(f"RUN built {library} sha256={digest}")


if __name__ == "__main__":
    main()
