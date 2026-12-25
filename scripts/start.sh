#!/usr/bin/env bash
# start.sh [--five-stages]: start the server in the background and wait until it answers. Stop it with scripts/stop.sh.
# --five-stages: the experimental layout of options/prefill-five-stages, which reads faster and writes slower.
source "$(dirname "$0")/common.sh"
option=$ROOT/options/prefill-five-stages template=$ROOT/config/serve.yaml.in
case "${1:-}" in '') five= ;; --five-stages) five=1 template=$option/serve.yaml.in ;; *) die "unknown word $1; the only one is --five-stages" ;; esac
need_commands curl ss setsid nvidia-smi
run=$BUILD_DIR/run pidfile=$BUILD_DIR/run/server.pid log=$BUILD_DIR/run/server.log
[ -e "$VENV/.engine" ] && [ -e "$BUILD_DIR/kernels/source" ] || die "the engine is not built; run scripts/build.sh first"
[ -f "$MODEL_DIR/complete" ] || die "there is no converted model in $MODEL_DIR; run scripts/weights.sh and scripts/convert.sh first"
mkdir -p -m 700 "$STORE_DIR"
[ "$(($(stat -Lc 0%a "$STORE_DIR") & 077))" = 0 ] || die "the folder of saved conversations can be opened by others, and the engine refuses that: chmod 700 $STORE_DIR"
[[ $PORT =~ ^[0-9]+$ ]] || die "config/settings.env: PORT must be a number, it is $PORT"
text=$(cat "$template")
for name in MODEL_DIR SERVED_MODEL_NAME HOST PORT; do text=${text//"@$name@"/"${!name}"}; done

answers() {  # wait until process $pid answers; with five stages, look also whether every worker was told the card's true size
  local at=$HOST from=$SECONDS said=0; [ "$at" != 0.0.0.0 ] || at=127.0.0.1
  until curl -fs --noproxy '*' -o /dev/null -m 5 "http://$at:$PORT/health"; do
    if ! kill -0 "$pid" 2> /dev/null; then
      rm -f "$pidfile"
      echo "start.sh: the server ended while it was loading. What its log says last:" >&2
      { grep -E '(Error|error|refus|requires)' "$log" || true; } | tail -5 | cut -c1-300 >&2
      die "the whole log: $log"
    fi
    if [ $((SECONDS - from)) -ge $((said + 60)) ]; then said=$((SECONDS - from)); say "loading, $((said / 60)) min"; fi
    sleep 3
  done
  waited=$((SECONDS - from))
  [ -z "$five" ] || "$PY" -I "$option/check_cores.py" "$log" 20 || { bash "$ROOT/scripts/stop.sh"; die "a worker would compute with another card size, so the server was ended again; its log: $log"; }
}
# What the server is made of. A running one is the right one only if all of this is still the same.
made_of=$(printf '%s\n' "$text" "CARDS=$CARDS" "CARD_LIMIT_MIB=$CARD_LIMIT_MIB" "STORE_DIR=$STORE_DIR"; cat "$ROOT/config/engine.env" ${five:+"$option/switches.env"} "$VENV/.engine" "$BUILD_DIR/kernels/source")
if pid=$(server); then
  [ "$made_of" = "$(cat "$run/made-of" 2> /dev/null)" ] || die "the server (process $pid) was started with other settings, in the other layout or before the last build; end it first: scripts/stop.sh"
  say "the server was started before, process $pid, log $log"; answers
  say "it answers: http://$HOST:$PORT/v1, model $SERVED_MODEL_NAME"; exit 0
fi
! ss -Hltn "sport = :$PORT" | grep -q . || die "port $PORT is in use by another program; name another PORT in config/settings.env"
cards=$("$PY" -I "$ROOT/scripts/cards.py" "$CARDS")
busy=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i "$cards") || die "nvidia-smi does not say whether the cards are free"
[ -z "$busy" ] || die "the cards are in use; end these programs first (process, memory): $(echo $busy)"
mkdir -p "$run"

printf '%s\n' "$text" > "$run/serve.yaml"; printf '%s\n' "$made_of" > "$run/made-of"

[ -f "$log" ] && mv "$log" "$log.before"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$cards
told=()
if [ -n "$five" ]; then
  # Two workers share a card there, under NVIDIA's MPS service. The page of the option says why each of these lines is needed.
  need_commands nvidia-cuda-mps-control gcc
  ! pgrep -x nvidia-cuda-mps > /dev/null || die "an MPS service is running already; end it first: scripts/stop.sh if it was started from here, otherwise echo quit | nvidia-cuda-mps-control"
  gcc -O2 -shared -fPIC -o "$run/libcores.so" "$option/cores.c" -ldl
  export CUDA_MPS_PIPE_DIRECTORY=$run/mps CUDA_MPS_LOG_DIRECTORY=$run/mps/log
  mkdir -p -m 700 "$run/mps" "$run/mps/log"
  env -u CUDA_VISIBLE_DEVICES nvidia-cuda-mps-control -d
  trap '[ $? = 0 ] || ! [ -e "$run/mps/nvidia-cuda-mps-control.pid" ] || echo "quit -t 30" | nvidia-cuda-mps-control' EXIT
  export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=97 LAYOUT_SWITCHES=$option/switches.env
  told=(env LD_PRELOAD="$run/libcores.so" V41_CARD_CORES=80)
fi
cd "$run"  # Python looks for vllm in the current folder first, and engine/src has one that is not compiled
setsid bash "$ROOT/scripts/engine_env.sh" ${told[@]+"${told[@]}"} "$PY" -m vllm.entrypoints.openai.api_server --config "$run/serve.yaml" > "$log" 2>&1 < /dev/null &
pid=$!; echo "$pid" > "$pidfile"
say "cards $cards, process $pid, log $log"
say "loading; the first start reads 300 GB from the drive. Ctrl-C ends the server again"
trap 'trap - INT; echo; bash "$ROOT/scripts/stop.sh"; exit 130' INT
answers
say "ready after $waited s: http://$HOST:$PORT/v1, model $SERVED_MODEL_NAME. Try it: scripts/smoke.sh"
