#!/usr/bin/env bash
# weights.sh: download the checkpoint, 429 GB, into CHECKPOINT_DIR and check every file against config/weights.txt. Start it again after a
# break: it goes on where it was. A file that was checked once is not read again.
source "$(dirname "$0")/common.sh"
need_commands curl sha256sum stat xargs
mkdir -p "$CHECKPOINT_DIR"
list=$(grep -v '^#' "$ROOT/config/weights.txt")
left=$(while read -r _ _ _ name bytes _; do [ -e "$CHECKPOINT_DIR/$name.ok" ] || [ -f "$CHECKPOINT_DIR/$name" ] || echo "$bytes"; done <<< "$list" | awk '{s += $1} END {print int(s / 1e9) + 1}')
need_space "$CHECKPOINT_DIR" "$left" "the rest of the checkpoint"

fetch() {  # repository, revision, path there, name here, bytes, sha256
  local file=$DIR/$4
  [ -e "$file.ok" ] && [ "$(stat -Lc %s "$file")" = "$5" ] && return
  if ! [ -f "$file" ]; then
    echo "download $4, $(($5 / 1000000)) MB"
    if ! [ -f "$file.part" ] || [ "$(stat -c %s "$file.part")" -lt "$5" ]; then
      curl -fsSL -C - -o "$file.part" "https://huggingface.co/$1/resolve/$2/$3" || { echo "weights.sh: $4: the download stopped; start again to go on" >&2; return 1; }
    fi
    mv "$file.part" "$file"
  fi
  [ "$(sha256sum < "$file" | cut -d' ' -f1)" = "$6" ] || { mv "$file" "$file.bad"; echo "weights.sh: $4 is not the published file; it is now $file.bad. Delete it and start again" >&2; return 1; }
  touch "$file.ok"; echo "checked  $4"
}
export -f fetch; export DIR=$CHECKPOINT_DIR
xargs -P 4 -L 1 bash -c 'fetch "$@" || exit 1' fetch <<< "$list" || die "not every file is there yet, see above"
say "the checkpoint is complete: $CHECKPOINT_DIR. Next: scripts/convert.sh"
