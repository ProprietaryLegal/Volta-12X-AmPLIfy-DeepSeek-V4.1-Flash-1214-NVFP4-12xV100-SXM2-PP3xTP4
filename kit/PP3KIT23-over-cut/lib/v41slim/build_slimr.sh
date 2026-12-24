#!/bin/bash
# build_slimr.sh SOURCES OUT: v41slimr.so, the router in little program.
set -euo pipefail
src=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I"$src" -Xptxas=-v -shared "$src/slim_route.cu" -o "$out/v41slimr.so" 2> "$out/build.log"
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "Compiling entry function" "$out/build.log")" ]
sha256sum "$out/v41slimr.so" | cut -d' ' -f1 > "$out/v41slimr.sha256"
