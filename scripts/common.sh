# Sourced by every script here: where things are, how a refusal looks. Not run by itself.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
SETTINGS=$ROOT/config/settings.env

die() { echo "$(basename "$0"): $*" >&2; exit 1; }
say() { echo "== $*"; }

[ -f "$SETTINGS" ] || cp "$ROOT/config/settings.env.example" "$SETTINGS"
while IFS='=' read -r name value; do
  case "$name" in
    '' | \#*) continue ;;
    BUILD_DIR | CHECKPOINT_DIR | MODEL_DIR | STORE_DIR)
      case "$value" in '') die "config/settings.env: $name is empty" ;; /*) ;; *) value=$ROOT/${value#./} ;; esac ;;
    HOST | PORT | SERVED_MODEL_NAME | CARDS | CARD_LIMIT_MIB | JOBS) [ -n "$value" ] || die "config/settings.env: $name is empty" ;;
    *) die "config/settings.env: unknown setting $name" ;;
  esac
  declare -r "$name=$value"
done < "$SETTINGS"
for name in BUILD_DIR CHECKPOINT_DIR MODEL_DIR STORE_DIR HOST PORT SERVED_MODEL_NAME CARDS CARD_LIMIT_MIB JOBS; do
  [ -n "${!name:-}" ] || die "config/settings.env: $name is missing; see config/settings.env.example"
done
for name in ROOT BUILD_DIR CHECKPOINT_DIR MODEL_DIR STORE_DIR; do
  [[ ${!name} != *[[:space:]]* ]] || die "there is a space in the folder name \"${!name}\", and the compiler's build files break at it. Clone into another folder, or name another one in config/settings.env"
done
VENV=$BUILD_DIR/venv PY=$BUILD_DIR/venv/bin/python
CUDA_128=$BUILD_DIR/cuda-12.8 CUDA_126=$BUILD_DIR/cuda-12.6 CUDA_124=$BUILD_DIR/cuda-12.4

need_commands() {
  local c missing=()
  for c in "$@"; do
    command -v "$c" > /dev/null || { case $c in nvidia-*) die "$c is missing: the NVIDIA driver is not installed (550 to 580, see RUNNING.md)" ;; esac; missing+=("$c"); }
  done
  [ "${#missing[@]}" = 0 ] || die "missing on this machine: ${missing[*]}. On Ubuntu 24.04: sudo apt-get install -y \$(cat config/apt-packages.txt)"
}
need_space() {  # need_space FOLDER GB WHAT
  mkdir -p "$1"
  local free; free=$(df -B1000000000 --output=avail "$1" | tail -1 | tr -d ' ')
  [ "$free" -ge "$2" ] || die "$3 needs $2 GB free in $1, there are $free GB. Free some, or name another folder in config/settings.env"
}
