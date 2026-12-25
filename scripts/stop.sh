#!/usr/bin/env bash
# stop.sh: end the server that scripts/start.sh started, and wait until its cards are free.
source "$(dirname "$0")/common.sh"
pidfile=$BUILD_DIR/run/server.pid
[ -f "$pidfile" ] || { say "no server was started from here"; exit 0; }
pid=$(cat "$pidfile")
if ! tr '\0' ' ' 2> /dev/null < "/proc/$pid/cmdline" | grep -qF "$BUILD_DIR/run/serve.yaml"; then rm "$pidfile"; say "the server had ended already"; exit 0; fi
kill -TERM -- "-$pid"
for _ in $(seq 120); do pgrep -g "$pid" > /dev/null || break; sleep 1; done
if pgrep -g "$pid" > /dev/null; then die "it has not ended after two minutes: process group $pid. To end it by force: kill -KILL -- -$pid"; fi
rm "$pidfile"
if [ -e "$BUILD_DIR/run/mps/nvidia-cuda-mps-control.pid" ]; then
  echo "quit -t 30" | CUDA_MPS_PIPE_DIRECTORY=$BUILD_DIR/run/mps nvidia-cuda-mps-control; say "the MPS service of the five-stage layout ended"
fi
say "stopped"
