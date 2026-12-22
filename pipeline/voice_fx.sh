#!/usr/bin/env bash
# Free "studio" cleanup for every voice track (raw samples and Chatterbox output):
# denoise, cut rumble, warm/presence EQ, de-ess, compression, loudness to -14 LUFS (Shorts/TikTok level).
# usage: pipeline/voice_fx.sh in.(wav|m4a|mp3) out.wav [full|light]
# light = no denoise and gentle compression, so an acted voice keeps its character.
set -euo pipefail
if [ "${3:-full}" = light ]; then
  exec ffmpeg -loglevel error -y -i "$1" -ac 1 -ar 48000 -af "\
highpass=f=70,equalizer=f=3500:t=q:w=1.2:g=2,\
acompressor=threshold=-18dB:ratio=2:attack=10:release=120:makeup=2,\
alimiter=limit=0.95,loudnorm=I=-14:TP=-1.5:LRA=11" "$2"
fi
ffmpeg -loglevel error -y -i "$1" -ac 1 -ar 48000 -af "\
highpass=f=80,afftdn=nr=12:nf=-40:tn=1,\
equalizer=f=200:t=q:w=1:g=2,equalizer=f=3500:t=q:w=1.2:g=3,equalizer=f=7500:t=q:w=2:g=-3,\
acompressor=threshold=-20dB:ratio=3:attack=5:release=80:makeup=4,\
alimiter=limit=0.95,loudnorm=I=-14:TP=-1.5:LRA=9" "$2"
