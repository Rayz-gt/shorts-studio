"""Real recorded gasps, screams, laughs and crowds that may be used in videos that earn: only clips their makers gave away (CC0).

Source: FSD50K, a labelled set of Freesound clips. python pipeline/reactions.py OUT   writes OUT/KIND_ID.flac and OUT/sources.json
What to fetch, how many of each and the longest clip come from runs/reactions.json.
"""
import csv, json, os, re, sys
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO, ASK = "Fhrozen/FSD50k", json.load(open("runs/reactions.json"))
WANT, LONGEST, SKIP = ASK["want"], ASK.get("longest", 6), ASK.get("skip", "dog|cat|animal|goat|crowd")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
get = lambda p: hf_hub_download(REPO, p, repo_type="dataset")
found, sources = {k: 0 for k in WANT}, []
for part in ("dev", "eval"):
    info = json.load(open(get(f"metadata/{part}_clips_info_FSD50K.json")))
    for r in csv.DictReader(open(get(f"labels/{part}.csv"))):
        i, kinds = info[r["fname"]], r["labels"].split(",")
        kind = next((k for k in WANT if k in kinds), None)
        if not kind or found[kind] >= WANT[kind] or "publicdomain/zero" not in i["license"] or re.search(SKIP, " ".join(i["tags"] + [i["title"]]), re.I):
            continue
        wav = get(f"clips/{part}/{r['fname']}.wav")
        y, sr = sf.read(wav, always_2d=True)
        secs = len(y) / sr
        if secs > LONGEST:
            continue
        sf.write(f"{out}/{kind}_{r['fname']}.flac", y.mean(1), sr)
        found[kind] += 1
        sources.append({"file": f"{kind}_{r['fname']}", "title": i["title"], "by": i.get("uploader"), "tags": i["tags"][:10], "secs": round(secs, 1), "about": i["description"][:140]})
json.dump(sources, open(f"{out}/sources.json", "w"), indent=1)
print(found)
