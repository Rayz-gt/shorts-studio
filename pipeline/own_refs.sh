#!/bin/bash
# Aaryan's own two recordings (encrypted in the repo), brightened for the voice model. usage: own_refs.sh REFS_DIR
set -e
for w in krispin nana_peel; do
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:VOICE_KEY -in voices/$w.enc -out /tmp/$w.raw
  ffmpeg -loglevel error -y -i /tmp/$w.raw -ac 1 -ar 48000 -af "highpass=f=80,equalizer=f=300:t=q:w=1:g=-3,equalizer=f=4000:t=q:w=1:g=4,loudnorm=I=-18:TP=-2" -ar 48000 "$1/$w.wav"
  rm /tmp/$w.raw
done
