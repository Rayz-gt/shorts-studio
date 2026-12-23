"""Turn an episode (plus optional casting lines) into the job list for dia_cpu.py.
usage: python pipeline/voice_jobs.py season/ep001.json OUT.json [--alts]
--alts also voices one line per character with the second casting option.
OUT.json.key is a fingerprint of the words and the casting: when the published voices already carry it, they are reused."""
import hashlib, json, sys
ep, v = json.load(open(sys.argv[1])), json.load(open("season/voices.json"))
key = lambda ref, who: who if ref.startswith("enc:") else ref.split(":")[1]
jobs, seen = [], set()
for shot in ep["shots"]:
    for l in shot.get("lines", []):
        jobs.append({"id": l["id"], "who": l["who"], "ref": key(v[l["who"]]["ref"], l["who"]), "text": l["text"], **{k: l[k] for k in ("seed", "temperature") if k in l}})
        if "--alts" in sys.argv and "alt" in v[l["who"]] and l["who"] not in seen:
            seen.add(l["who"])
            jobs.append({"id": l["id"] + "_alt", "who": l["who"], "ref": key(v[l["who"]]["alt"], l["who"]), "text": l["text"]})
if "--alts" in sys.argv and "pepper" not in seen:
    for f in ("ref", "alt"):
        jobs.append({"id": "pepper" + ("_alt" if f == "alt" else ""), "who": "pepper", "ref": key(v["pepper"][f], "pepper"),
                     "text": "Evening, ladies. Don't get up. Actually, do get up. I'm a large. (laughs)"})
main = [j for j in jobs if "_alt" not in j["id"] and j["id"] != "pepper"]
open(sys.argv[2] + ".key", "w").write(hashlib.sha256(json.dumps(main, sort_keys=True).encode()).hexdigest())
only = [a.split("=")[1].split(",") for a in sys.argv if a.startswith("--only=")]     # redo just these lines; the rest stay as published
if only:
    jobs = [j for j in jobs if j["id"] in only[0]]
json.dump(jobs, open(sys.argv[2], "w"), indent=1)
print(len(jobs), "jobs")
