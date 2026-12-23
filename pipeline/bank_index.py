"""Add freshly recorded packs to the bank's index. usage: bank_index.py UNPACKED_DIR BANK_DIR
index.json: {line key: pack}; report.json: how each recording scored. Packs nothing points to any more are deleted."""
import glob, json, os, sys

new, bank = sys.argv[1], sys.argv[2]
load = lambda f: json.load(open(f)) if os.path.exists(f) else {}
index, report = load(f"{bank}/index.json"), load(f"{bank}/report.json")
added = 0
for d in sorted(glob.glob(f"{new}/*")):
    pack = os.path.basename(d)
    rows = {r["id"]: r for f in glob.glob(f"{d}/report*.json") for r in json.load(open(f)) if r.get("chosen")}
    for f in glob.glob(f"{d}/*.flac"):
        key = os.path.basename(f)[:-5]
        index[key] = pack; added += 1
        report[key] = {k: rows.get(key, {}).get(k) for k in ("who", "score", "same", "mos", "gap", "secs", "heard")}
for f in glob.glob(f"{bank}/*.enc"):
    if os.path.basename(f)[:-4] not in index.values():
        os.remove(f)
json.dump(index, open(f"{bank}/index.json", "w"), indent=0, sort_keys=True)
json.dump(report, open(f"{bank}/report.json", "w"), indent=0, sort_keys=True)
print(added, "recordings added;", len(index), "in the bank")
