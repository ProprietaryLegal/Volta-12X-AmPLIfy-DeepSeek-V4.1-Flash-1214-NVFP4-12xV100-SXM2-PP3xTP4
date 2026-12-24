#!/bin/bash
# build.sh OUT: the prompt layer and index libraries, as they were compiled on 2026-12-23. No card is used; the server is down.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) out=${1:?usage: build.sh OUT}
mkdir "$out"
for name in v41pf23_layer v41pf23_index v41pf23_long; do
  extra=(); if [ "$name" = v41pf23_layer ]; then extra=(--fmad=false); fi # as the served library was compiled
  /usr/local/cuda-12.8/bin/nvcc "${extra[@]}" -std=c++17 -O3 -arch=sm_70 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v -o "$out/$name.so" "$here/$name.cu" > "$out/$name.build" 2>&1
done
# The index push's third form, a trial the engine never launches (v41_index_push.py: variant 1), spills 136 bytes; the others spill nothing.
if grep -E ' [1-9][0-9]* bytes spill' "$out/v41pf23_layer.build"; then exit 1; fi
(cd "$out" && sha256sum v41pf23_*.so)
