#!/bin/bash
# build.sh OUT: the hand-off, row-sum and the two Engram reader libraries, as they were compiled on 2026-12-23. No card is used; the server is down.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) out=${1:?usage: build.sh OUT}
mkdir "$out"
for name in v41lk23_exchange v41lk23_hop; do
  /usr/local/cuda-12.8/bin/nvcc -std=c++17 --diag-error=940 -Xcompiler=-Werror=return-type -O3 -arch=sm_70 --shared -Xcompiler=-fPIC \
    --ptxas-options=-v -lineinfo "$here/$name.cu" -o "$out/$name.so" > "$out/$name.build" 2>&1
  if grep -E ' [1-9][0-9]* bytes spill' "$out/$name.build"; then exit 1; fi
done
g++ -std=c++17 -O2 -fPIC -shared -pthread -o "$out/v41lk23_engram.so" "$here/engram_reader.cpp"
g++ -DV41_ENGRAM_IDLE_NS=200000 -std=c++17 -O2 -fPIC -shared -pthread -o "$out/v41bt23_engram.so" "$here/engram_reader.cpp"   # the chunks' own reader
(cd "$out" && sha256sum v41lk23_*.so v41bt23_*.so)
