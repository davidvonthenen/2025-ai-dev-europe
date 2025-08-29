#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <folder> [extension]" >&2
  exit 1
fi

INPUT_DIR=$(realpath "$1")
EXTENSION="${2:-mp4}"

[[ -d "$INPUT_DIR" ]] || { echo "Directory not found: $INPUT_DIR" >&2; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg not in PATH" >&2; exit 1; }

echo "▶ Processing *.$EXTENSION files in '$INPUT_DIR'…"
shopt -s nullglob  # avoid literal pattern if no match

for VIDEO_PATH in "$INPUT_DIR"/*."$EXTENSION" "$INPUT_DIR"/*."${EXTENSION^^}"; do
  [[ -e "$VIDEO_PATH" ]] || { echo "  (no matching files)"; break; }

  VIDEO_FILE=$(basename "$VIDEO_PATH")
  VIDEO_BASE="${VIDEO_FILE%.*}"
  FRAME_DIR="${INPUT_DIR}/${VIDEO_BASE}"

  mkdir -p "$FRAME_DIR"

  echo "• Extracting $VIDEO_FILE → $FRAME_DIR"
  ffmpeg -hide_banner -loglevel error \
         -i "$VIDEO_PATH"  \
         -vsync 0          \
         -c:v png -compression_level 0 \
         "$FRAME_DIR/frame_%06d.png"
done

echo "✓ Done."
