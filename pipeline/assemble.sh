#!/usr/bin/env bash
# Join rendered frames + voice + captions into a 1080x1920 vertical MP4.
#   pipeline/assemble.sh build/frames build/voice.wav build/timings.json build/out.mp4
set -euo pipefail
FRAMES=$1 VOICE=$2 TIMINGS=$3 OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
FONTS=$(cd "$HERE/../assets/fonts" && pwd)
python3 "$HERE/captions.py" "$TIMINGS" "$(dirname "$OUT")/captions.ass"
# frames are numbered by frame index at 12 fps; ffmpeg's image2 needs a contiguous sequence from 0
ffmpeg -hide_banner -loglevel error -y -framerate 12 -start_number 0 -i "$FRAMES/f%05d.jpg" -i "$VOICE" \
  -filter_complex "[0:v]scale=1080:1920:flags=lanczos,fps=24,subtitles=$(dirname "$OUT")/captions.ass:fontsdir=$FONTS,format=yuv420p[v];[1:a]aformat=sample_rates=48000:channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=11[a]" \
  -map "[v]" -map "[a]" -c:v libx264 -preset medium -crf 19 -profile:v high -c:a aac -b:a 160k -shortest -movflags +faststart "$OUT"
ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT"
