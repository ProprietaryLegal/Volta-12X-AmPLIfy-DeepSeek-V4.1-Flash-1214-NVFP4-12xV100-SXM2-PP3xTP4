#!/bin/bash
# build_split.sh SOURCES ENGINE OUT [-DAHEAD=n]: v41split.so. The decode of the weights and the multiply come from the engine's own file.
set -euo pipefail
src=$(realpath "$1"); engine=$(realpath "$2"); mkdir -p "$3"; out=$(realpath "$3")
dmv=$engine/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh
echo "54caa54e76ab20a889000d08a927c3bbf23ef9e49e4a94cbbbb0961c14e3e99e  $dmv" | sha256sum -c --quiet
line=$(grep -n -m1 "uint32_t x_fold(" "$dmv" | cut -d: -f1)
{ head -n $((line - 2)) "$dmv"; echo "}  // namespace"; } > "$out/dmv_load.cuh"
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I"$out" "${@:4}" -Xptxas=-v -shared "$src/slim_split.cu" -o "$out/v41split.so" 2> "$out/build.log"
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "Compiling entry function" "$out/build.log")" ]
sha256sum "$out/v41split.so" | cut -d' ' -f1 > "$out/v41split.sha256"
