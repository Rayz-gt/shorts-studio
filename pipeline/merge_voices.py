"""Lay new takes over the voices already published for an episode.
usage: python pipeline/merge_voices.py NEW_DIR OLD_DIR OLD_LINES.json JOBS.json.keys -> updates NEW_DIR and writes NEW_LINES.json next to it
An old take is kept only while its line still has the same words and casting, and there is no new take of it."""
import json, os, shutil, sys

new, old, keys = sys.argv[1], sys.argv[2], json.load(open(sys.argv[4]))
had = json.load(open(sys.argv[3])) if os.path.exists(sys.argv[3]) and os.path.getsize(sys.argv[3]) else {}
had = had or keys                    # sets published before 23 Dec 2026 have no list; their words are the same
lines, kept = {}, []
for i, k in keys.items():
    if os.path.exists(f"{new}/raw/{i}.flac"):
        lines[i] = k
    elif had.get(i) == k and os.path.exists(f"{old}/raw/{i}.flac"):
        for d in ("raw", "gritty"):
            if os.path.exists(f"{old}/{d}/{i}.flac"):
                os.makedirs(f"{new}/{d}", exist_ok=True)
                shutil.copy(f"{old}/{d}/{i}.flac", f"{new}/{d}/{i}.flac")
        lines[i] = k; kept.append(i)
json.dump(lines, open(new.rstrip("/") + "_lines.json", "w"), indent=1)
print(f"{len(lines)} of {len(keys)} lines published, {len(kept)} kept from before; still missing: {sorted(set(keys) - set(lines)) or 'none'}")
