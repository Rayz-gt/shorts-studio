"""The voice bank: every line of the show is recorded once, checked, and used whenever an episode needs it.

usage: python pipeline/voice_jobs.py need WHAT INDEX.json JOBS.json [--redo=b1,h1]
           WHAT is an episode file, or "season" for every line anyone could say on any day. JOBS gets what is not in the bank yet.
       python pipeline/voice_jobs.py packs EPISODE.json INDEX.json        -> names the packs this episode needs
       python pipeline/voice_jobs.py lay EPISODE.json UNPACKED_DIR OUT_DIR -> copies each line's recording to OUT_DIR/<line id>.flac
A line is known by who says it, the words, the delivery and the voice itself: change any of them and it is recorded again.
INDEX: {"line key": "pack name"}
"""
import hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
V = json.load(open(os.path.join(HERE, "..", "season", "voices.json")))


def job(who, text, style):
    v = V[who]
    j = {"who": who, "ref": who, "text": text, "style": f"{v['voice']}, {style}", "prompt": v["prompt"]}
    key = hashlib.sha256(json.dumps([j, v.get("version", 1)], sort_keys=True).encode()).hexdigest()[:14]
    return {"id": key, **j, "both": True, "takes": 6}


def lines(ep):
    return [l for s in ep["shots"] for l in s.get("lines", [])]


def main():
    what = sys.argv[2]
    ep = None if what == "season" else json.load(open(what))
    if sys.argv[1] == "need":
        index = json.load(open(sys.argv[3])) if os.path.exists(sys.argv[3]) and os.path.getsize(sys.argv[3]) else {}
        redo = next((a[7:].split(",") for a in sys.argv if a.startswith("--redo=")), [])
        if ep:
            jobs = [{**job(l["who"], l["text"], l["style"]), "line": l["id"]} for l in lines(ep)]
        else:
            import build_episode
            jobs = [job(x["who"], x["text"], x["style"]) for x in build_episode.every_line()]
        jobs = list({j["id"]: j for j in jobs if j["id"] not in index or j.get("line") in redo or j["id"] in redo}.values())
        json.dump(jobs, open(sys.argv[4], "w"), indent=1)
        print(len(jobs), "lines to record")
    elif sys.argv[1] == "packs":
        index = json.load(open(sys.argv[3]))
        print("\n".join(sorted({index[k] for l in lines(ep) if (k := job(l["who"], l["text"], l["style"])["id"]) in index})))
    else:
        os.makedirs(sys.argv[4], exist_ok=True)
        for l in lines(ep):
            f = f"{sys.argv[3]}/{job(l['who'], l['text'], l['style'])['id']}.flac"
            if os.path.exists(f):
                shutil.copy(f, f"{sys.argv[4]}/{l['id']}.flac")
            else:
                print("no recording of", l["id"], l["who"])


if __name__ == "__main__":
    main()
