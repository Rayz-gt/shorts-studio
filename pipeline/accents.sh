#!/bin/bash
# Print the accent of every published clip in renders:voices/<set>/. usage: accents.sh SET (Python 3.11)
bash "$(dirname "$0")/get_ffmpeg.sh"; export PATH="$HOME/bin:$PATH"
timeout 300 pip -q install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
timeout 300 pip -q install speechbrain==1.0.3 "huggingface_hub<0.30" "numpy<2.3" soundfile
git fetch -q origin renders; mkdir -p c
git show "FETCH_HEAD:voices/$1/voices.tgz.enc" | openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:VOICE_KEY | tar xz -C c
python pipeline/accent.py c/raw/*.flac 2>&1 | grep -v Warning
