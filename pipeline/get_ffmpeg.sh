#!/bin/bash
# ffmpeg from PyPI for the workflows: Ubuntu's package server sometimes hangs for minutes, PyPI doesn't.
set -e
for t in 1 2 3; do timeout 90 pip -q install imageio-ffmpeg==0.6.0 && break; done
mkdir -p "$HOME/bin"
ln -sf "$(python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" "$HOME/bin/ffmpeg"
echo "$HOME/bin" >> "$GITHUB_PATH"
"$HOME/bin/ffmpeg" -version | head -1
