"""Turn an episode into the job list for vox.py.
usage: python pipeline/voice_jobs.py season/ep001.json OUT.json [--only=b1,h1] [--have=lines.json]
--have is what is already published: a line with the same words, voice and delivery is not voiced again.
--only redoes just these lines, published or not.
OUT.json.keys holds a fingerprint of every line of the episode, for merge_voices.py."""
import hashlib, json, os, sys


def delivery(l, v):
    """How to say it: the line's own note, or one read off the punctuation, on top of who is speaking."""
    how = l.get("style")
    if not how:
        t = l["text"]
        how = ("loud, outraged" if t.count("!") > 1 or "?!" in t else "lively, animated" if "!" in t else "curious" if t.strip().endswith("?") else "natural, conversational")
    return f"{v['voice']}, {how}"


def main():
    opt = {a.split("=")[0]: a.partition("=")[2] for a in sys.argv[3:]}
    ep, v = json.load(open(sys.argv[1])), json.load(open("season/voices.json"))
    jobs = [{"id": l["id"], "who": l["who"], "ref": l["who"], "take_of": v[l["who"]].get("version", 1), "text": l["text"], "style": delivery(l, v[l["who"]]),
             "prompt": v[l["who"]]["prompt"], "both": True, "takes": 5, **{k: l[k] for k in ("seed", "cfg") if k in l}}
            for shot in ep["shots"] for l in shot.get("lines", [])]
    keys = {j["id"]: hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16] for j in jobs}
    json.dump(keys, open(sys.argv[2] + ".keys", "w"), indent=1)
    have = json.load(open(opt["--have"])) if opt.get("--have") and os.path.exists(opt["--have"]) and os.path.getsize(opt["--have"]) else {}
    if "--only" in opt:
        jobs = [j for j in jobs if j["id"] in opt["--only"].split(",")]
    else:
        jobs = [j for j in jobs if have.get(j["id"]) != keys[j["id"]]]
    json.dump(jobs, open(sys.argv[2], "w"), indent=1)
    print(len(jobs), "jobs")


if __name__ == "__main__":
    main()
