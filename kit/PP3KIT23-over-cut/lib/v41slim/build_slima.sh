#!/bin/bash
# build_slima.sh SOURCES OUT: v41slima.so, attend6 in little program.
set -euo pipefail
src=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
grep -q "cudaFuncAttributeMaxDynamicSharedMemorySize" "$src/attend6_c.cu"
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I"$src" -Xptxas=-v -shared "$src/attend6_c.cu" -o "$out/v41slima.so" 2> "$out/build.log"
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "Compiling entry function" "$out/build.log")" ]
sha256sum "$out/v41slima.so" | cut -d' ' -f1 > "$out/v41slima.sha256"
