#!/bin/bash
# build_slimx.sh SOURCES OUT: v41slimx.so, the experts' two multiplies in little program.
set -euo pipefail
src=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
# shared memory taken at the launch would need an opt-in above 48 KB; this source has none, its 8 and 16 KB are fixed
if grep -q "extern __shared__" "$src/slim_experts.cu"; then grep -q "cudaFuncAttributeMaxDynamicSharedMemorySize" "$src/slim_experts.cu"; fi
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I"$src" -Xptxas=-v -shared "$src/slim_experts.cu" -o "$out/v41slimx.so" 2> "$out/build.log"
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "Compiling entry function" "$out/build.log")" ]
sha256sum "$out/v41slimx.so" | cut -d' ' -f1 > "$out/v41slimx.sha256"
