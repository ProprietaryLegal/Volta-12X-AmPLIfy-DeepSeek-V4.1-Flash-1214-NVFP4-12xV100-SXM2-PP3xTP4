#!/bin/bash
# build.sh OUT [-DBREAK_...]: v41emc.so and its digest (CUDA 12.x's nvcc, sm_70). No card is used.
set -euo pipefail
here=$(dirname "$(realpath "$0")"); mkdir -p "$1"; out=$(realpath "$1")
nvcc --version | grep -q "release 12\." || { echo "nvcc 12.x is needed"; exit 1; }
flags=(-O3 -std=c++17 -gencode "arch=compute_70,code=sm_70" -I "$here")
nvcc "${flags[@]}" -Xcompiler=-fPIC,-fvisibility=default -Xptxas=-v "${@:2}" -shared "$here/coupling.cu" -o "$out/v41emc.so" 2> "$out/build.log" || { cat "$out/build.log"; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = 3 ] && [ "$(grep -c "Compiling entry function" "$out/build.log")" = 3 ]
sha256sum "$out/v41emc.so" | cut -d' ' -f1 > "$out/v41emc.sha256"
