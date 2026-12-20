# SPDX-License-Identifier: Apache-2.0
"""Build the SM70 second expert projection with the serving interpreter, server down."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("build requires CUDA_VISIBLE_DEVICES= (empty)")
    out.mkdir()
    for name in ("w2.cu", "binding.cpp", "w2.h", "fp4.cuh", "LICENSE.v100-skinny"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
    os.environ["MAX_JOBS"] = "1"
    from torch.utils.cpp_extension import load

    path = load(
        name="v41pfw2",
        sources=[str(out / name) for name in ("w2.cu", "binding.cpp")],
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
    library = out / "v41pfw2.so"
    if Path(path).resolve() != library:
        raise ValueError(f"unexpected output path: {path}")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    library.with_suffix(".sha256").write_text(digest + "\n")
    print(f"RUN built {library} sha256={digest}")


if __name__ == "__main__":
    main()
