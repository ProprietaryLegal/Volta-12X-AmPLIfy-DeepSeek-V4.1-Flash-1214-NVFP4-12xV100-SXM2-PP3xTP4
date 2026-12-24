#!/bin/bash
# build_slims.sh SOURCES OUT: v41slims.so, settle6 in little program for both halves of a layer.
set -euo pipefail
src=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I"$src" -Xptxas=-v -shared "$src/slim_settle.cu" -o "$out/v41slims.so" 2> "$out/build.log"
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "Compiling entry function" "$out/build.log")" ]
sha256sum "$out/v41slims.so" | cut -d' ' -f1 > "$out/v41slims.sha256"
