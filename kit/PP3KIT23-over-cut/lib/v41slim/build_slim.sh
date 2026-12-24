#!/bin/bash
# build_slim.sh SOURCES ENGINE OUT: v41slim.so. The decode of the weights and the multiply come from the engine's own file.
set -euo pipefail
src=$(realpath "$1"); engine=$(realpath "$2"); mkdir -p "$3"; out=$(realpath "$3")
# shared memory taken at the launch: above 48 KB the launch fails unless the kernel opted in, and no compiler says so
if grep -q "extern __shared__" "$src/slim.cu"; then grep -q "cudaFuncAttributeMaxDynamicSharedMemorySize" "$src/slim.cu"; fi
dmv=$engine/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh
echo "54caa54e76ab20a889000d08a927c3bbf23ef9e49e4a94cbbbb0961c14e3e99e  $dmv" | sha256sum -c --quiet
line=$(grep -n -m1 "uint32_t x_fold(" "$dmv" | cut -d: -f1)
{ head -n $((line - 2)) "$dmv"; echo "}  // namespace"; } > "$out/dmv_load.cuh"
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I"$out" -Xptxas=-v -shared "$src/slim.cu" -o "$out/v41slim.so" 2> "$out/build.log"
grep -q "0 bytes spill stores, 0 bytes spill loads" "$out/build.log"
sha256sum "$out/v41slim.so" | cut -d' ' -f1 > "$out/v41slim.sha256"
