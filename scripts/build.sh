#!/usr/bin/env bash
# build.sh: the Python environment, the engine from engine/src and every kernel library from kernels/, into BUILD_DIR. No card is used.
# One to three hours with JOBS=4. A finished part is not built again; to start over delete BUILD_DIR/venv, wheel or kernels.
source "$(dirname "$0")/common.sh"
need_commands python3.12 git gcc-14 g++-14 gcc-13 g++-13 patch objdump
[ -x "$CUDA_128/bin/nvcc" ] && [ -x "$CUDA_126/bin/nvcc" ] && [ -x "$CUDA_124/bin/nvcc" ] || die "the compiler is not there yet; run scripts/toolchain.sh first"
free=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$free" -ge $((JOBS * 4 + 4)) ] || die "$JOBS compilers at once need $((JOBS * 4 + 4)) GiB of free memory, there are $free; lower JOBS in config/settings.env"
need_space "$BUILD_DIR" 25 "the build"
logs=$BUILD_DIR/logs; mkdir -p "$logs"

if ! [ -e "$VENV/.packages" ]; then
  say "Python packages (about 6 GB), log $logs/packages.log"
  rm -rf "$VENV"; python3.12 -m venv "$VENV"
  "$PY" -m pip install --disable-pip-version-check --no-cache-dir --require-hashes --no-deps -r "$ROOT/config/requirements.txt" > "$logs/packages.log" 2>&1 \
    || die "the packages could not be installed; the end of the log: $(tail -3 "$logs/packages.log")"
  touch "$VENV/.packages"
fi

if ! ls "$BUILD_DIR"/wheel/*.whl > /dev/null 2>&1; then
  say "the engine, log $logs/engine.log"
  # Built in a copy: the clone stays as it is. A compile that was stopped goes on where it was.
  mkdir -p "$BUILD_DIR/engine"; cp -au "$ROOT/engine/src/." "$BUILD_DIR/engine/"
  (cd "$BUILD_DIR/engine" && env CUDA_HOME="$CUDA_128" PATH="$VENV/bin:$CUDA_128/bin:$PATH" CC=gcc-14 CXX=g++-14 CUDA_VISIBLE_DEVICES= \
    TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 VLLM_TARGET_DEVICE=cuda MAX_JOBS="$JOBS" NVCC_THREADS=1 \
    VLLM_VERSION_OVERRIDE=1.5.2.dev1277+volta12x "$PY" -m build --wheel --no-isolation --outdir "$BUILD_DIR/wheel.part" .) > "$logs/engine.log" 2>&1 \
    || die "the engine did not compile; the end of the log: $(tail -15 "$logs/engine.log")"
  mv "$BUILD_DIR/wheel.part" "$BUILD_DIR/wheel"
  rm -f "$VENV/.engine"
fi
if ! [ -e "$VENV/.engine" ]; then
  "$PY" -m pip install --disable-pip-version-check --no-deps --force-reinstall "$BUILD_DIR"/wheel/*.whl > "$logs/install.log" 2>&1 || die "the engine could not be installed, see $logs/install.log"
  touch "$VENV/.engine"; rm -f "$VENV/.kernels"
fi

if ! [ -e "$VENV/.kernels" ]; then
  say "the kernel libraries, reports in $BUILD_DIR/kernels"
  rm -rf "$BUILD_DIR/kernels" "$BUILD_DIR/bench"
  "$PY" -I "$ROOT/kernels/build.py" --engine "$ROOT/engine/src" --cuda-12.8 "$CUDA_128" --cuda-12.6 "$CUDA_126" --cuda-12.4 "$CUDA_124" --out "$BUILD_DIR/kernels" \
    --site "$VENV/lib/python3.12/site-packages" --bench "$BUILD_DIR/bench" --jobs "$JOBS"
  touch "$VENV/.kernels"
fi

# The driver brings libcuda.so.1; without it nothing here can be loaded, whether it is built right or not.
"$PY" -I -c 'import ctypes; ctypes.CDLL("libcuda.so.1")' 2> /dev/null || die "everything is built, but NOT CHECKED: this machine has no NVIDIA driver (libcuda.so.1). Install it and run scripts/build.sh again; only the check is left"
say "does what was built load?"
bash "$ROOT/scripts/engine_env.sh" "$PY" -I "$ROOT/scripts/check_engine.py" "$ROOT/kernels/libraries.toml" "$VENV/lib/python3.12/site-packages" "$BUILD_DIR/bench" \
  || die "the built engine does not load, see above"
say "built. Next: scripts/weights.sh"
