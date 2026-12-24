#!/bin/bash
# build_index.sh SOURCES OUT [FLAGS]: v41index.so and the checker program (-DNEW_SCORE: with slim_score.cuh). No card is used.
set -euo pipefail
src=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
flags=(-O3 -std=c++17 -Xcudafe --diag_suppress=128 -gencode arch=compute_70,code=sm_70 "${@:3}")
nvcc "${flags[@]}" -Xcompiler=-fPIC,-fvisibility=default -Xptxas=-v -shared "$src/slim_index.cu" -o "$out/v41index.so" 2> "$out/build.log" || { cat "$out/build.log"; exit 1; }
[ -n "${MAY_SPILL:-}" ] || [ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = "$(grep -c "bytes spill stores" "$out/build.log")" ]  # MAY_SPILL: spoiled builds
sha256sum "$out/v41index.so" | cut -d' ' -f1 > "$out/v41index.sha256"
nvcc "${flags[@]}" -lineinfo -Xcompiler=-fno-math-errno "$src/sani_index.cu" -o "$out/sani_index"  # no call of libm's sqrtf, which a newer build machine links as GLIBC_2.43
for f in "$out/v41index.so" "$out/sani_index"; do  # the serving host has glibc 2.39
  newest=$(objdump -T "$f" | grep -oE "GLIBC_[0-9.]+" | sort -V | tail -1)
  [ "$(printf '%s\n' "$newest" GLIBC_2.39 | sort -V | tail -1)" = GLIBC_2.39 ] || { echo "$f needs $newest, the serving host has 2.39"; exit 1; }
done
