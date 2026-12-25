#!/usr/bin/env bash
# stop.sh: end the server that scripts/start.sh started, and wait until its cards are free.
source "$(dirname "$0")/common.sh"
if pid=$(server); then
  kill -TERM -- "-$pid"
  for _ in $(seq 120); do pgrep -g "$pid" > /dev/null || break; sleep 1; done
  if pgrep -g "$pid" > /dev/null; then die "it has not ended after two minutes: process group $pid. To end it by force: kill -KILL -- -$pid"; fi
  say "stopped"
else say "no server of this folder is running"; fi
rm -f "$BUILD_DIR/run/server.pid"
# The MPS service of the five-stage layout outlives a server that ended by itself.
mps=$BUILD_DIR/run/mps
if [ "$(cat "/proc/$(cat "$mps/nvidia-cuda-mps-control.pid" 2> /dev/null)/comm" 2> /dev/null)" = nvidia-cuda-mps ]; then
  echo "quit -t 30" | CUDA_MPS_PIPE_DIRECTORY=$mps nvidia-cuda-mps-control; say "the MPS service of the five-stage layout ended"
fi
