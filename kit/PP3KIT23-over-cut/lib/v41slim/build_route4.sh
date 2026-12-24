#!/bin/bash
# build_route4.sh SOURCES OUT: v41route4.so, and its checker program. No card is used.
set -euo pipefail
src=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
flags=(-O3 -std=c++17 -Xcudafe --diag_suppress=128 -gencode arch=compute_70,code=sm_70)
nvcc "${flags[@]}" -Xcompiler=-fPIC,-fvisibility=default -Xptxas=-v -shared "$src/slim_route4.cu" -o "$out/v41route4.so" 2> "$out/build.log"
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "Compiling entry function" "$out/build.log")" ]
sha256sum "$out/v41route4.so" | cut -d' ' -f1 > "$out/v41route4.sha256"
nvcc "${flags[@]}" -lineinfo "$src/sani_route4.cu" -o "$out/sani_route4"
