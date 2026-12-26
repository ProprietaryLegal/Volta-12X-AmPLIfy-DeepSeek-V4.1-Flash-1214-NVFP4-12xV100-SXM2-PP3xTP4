#!/usr/bin/env bash
# weights.sh: download the checkpoint, 429 GB, into CHECKPOINT_DIR and check every file against config/weights.txt. Start it again after a
# break: it goes on where it was. A file that was checked once is not read again.
source "$(dirname "$0")/common.sh"
need_commands curl sha256sum stat xargs flock
if [ -f "$MODEL_DIR/complete" ]; then say "the converted model is complete, so the download is not needed any more: $MODEL_DIR. Next: scripts/start.sh"; exit 0; fi
fetch_list "$ROOT/config/weights.txt" "$CHECKPOINT_DIR" "the checkpoint"
say "the checkpoint is complete: $CHECKPOINT_DIR. Next: scripts/convert.sh"
