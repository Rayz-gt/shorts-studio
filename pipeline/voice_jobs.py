"""Turn an episode (plus optional casting lines) into the job list for dia_cpu.py.
usage: python pipeline/voice_jobs.py season/ep001.json OUT.json [--alts] [--only=l01,l07] [--have=lines.json]
--alts also voices one line per character with the second casting option.
--have is what is already published: a line with the same words and the same casting is not voiced again.
--only redoes just these lines, published or not.
OUT.json.keys holds a fingerprint of every line of the episode, for merge_voices.py."""
import hashlib, json, os, sys

opt = {a.split("=")[0]: a.partition("=")[2] for a in sys.argv[3:]}
ep, v = json.load(open(sys.argv[1])), json.load(open("season/voices.json"))
ref = lambda r, who: who if r.startswith("enc:") else r.split(":")[1]
jobs, seen = [], set()
for shot in ep["shots"]:
    for l in shot.get("lines", []):
        jobs.append({"id": l["id"], "who": l["who"], "ref": ref(v[l["who"]]["ref"], l["who"]), "text": l["text"], **{k: l[k] for k in ("seed", "temperature") if k in l}})
        if "--alts" in opt and "alt" in v[l["who"]] and l["who"] not in seen:
            seen.add(l["who"])
            jobs.append({"id": l["id"] + "_alt", "who": l["who"], "ref": ref(v[l["who"]]["alt"], l["who"]), "text": l["text"]})
if "--alts" in opt and "pepper" not in seen:
    for f in ("ref", "alt"):
        jobs.append({"id": "pepper" + ("_alt" if f == "alt" else ""), "who": "pepper", "ref": ref(v["pepper"][f], "pepper"),
                     "text": "Evening, ladies. Don't get up. Actually, do get up. I'm a large. (laughs)"})
keys = {j["id"]: hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16] for j in jobs}
json.dump(keys, open(sys.argv[2] + ".keys", "w"), indent=1)
have = json.load(open(opt["--have"])) if opt.get("--have") and os.path.getsize(opt["--have"]) else {}
if "--only" in opt:
    jobs = [j for j in jobs if j["id"] in opt["--only"].split(",")]
else:
    jobs = [j for j in jobs if have.get(j["id"]) != keys[j["id"]]]
json.dump(jobs, open(sys.argv[2], "w"), indent=1)
print(len(jobs), "jobs")
