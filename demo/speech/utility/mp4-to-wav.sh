#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# Directory to scan (default: current)
TARGET_DIR="${1:-.}"
shopt -s nullglob

# Check for MP4s
mp4s=("$TARGET_DIR"/*.mp4)
if [ ${#mp4s[@]} -eq 0 ]; then
  echo "🚫 No .mp4 files in '$TARGET_DIR'"; exit 1
fi

for infile in "${mp4s[@]}"; do
  outfile="${infile%.mp4}.wav"
  echo "🎯 Converting '$infile' → '$outfile'"

  # Check if output file already exists
  if [ -f "$outfile" ]; then
    echo "⚠️ Output file '$outfile' already exists. Skipping conversion."
    continue
  fi

  echo "⏳ Extracting audio from \"$(basename "$infile")\" → \"$(basename "$outfile")\""
  # ffmpeg -i "$infile" \
  #   -vn \                       # drop video stream
  #   -acodec pcm_s24le \         # 24‑bit PCM (hi‑res)
  #   -ar 48000 \                 # 48 kHz sample rate
  #   -ac 1 \                     # collapse to single (mono) channel
  #   "$outfile"                  # output file
  # ffmpeg -hide_banner -loglevel info \
  #   -i "$infile" \
  #   -vn \                       # drop video stream
  #   -acodec pcm_s16le \         # 24‑bit PCM (hi‑res)
  #   -ar 48000 \                 # 48 kHz sample rate
  #   -ac 1 \                     # collapse to single (mono) channel
  #   "$outfile"                  # output file
  ffmpeg -i "$infile" -vn -acodec pcm_s16le -ar 48000 -ac 1 "$outfile"

  echo "✅ Done."
done

echo "All done! Extracted ${#mp4_files[@]} file(s)."
