"""Last check before posting: can the words still be heard over the music and effects in the finished video?
usage: python pipeline/check_mix.py EPISODE.json VIDEO.mp4   (fails when less than 70% gets through)"""
import json, sys
from ears import Ears, closeness

ep = json.load(open(sys.argv[1]))
want = " ".join(l["text"] for s in ep["shots"] for l in s.get("lines", []))
got = Ears().hear(sys.argv[2])
score = closeness(want, got)
print(f"heard {score:.0%} of the script in the finished mix:", got)
sys.exit(score < 0.70)
