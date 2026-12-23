"""Voice lines with VoxCPM2 (Apache 2.0, 48 kHz) on an ordinary CPU.

usage: python pipeline/vox.py JOBS.json REFS_DIR OUT_DIR [--shard I/N] [--keep] [--minutes M]
JOBS: [{"id", "who", "text", "style": "how to say it", "ref": "clip name or the id of an earlier job", "takes": 3}]
No ref: the voice is invented from the style description. With a ref: that voice, said in that style.
With "both": true, the last two takes carry straight on from the clip instead, word for word: steadier voice, less acting.
Each take is checked by a speaker model (still the same person?), Whisper (right words, last word intact, no dead air) and DNSMOS (studio clean); the best one wins.
VOX_MODEL points at a local model folder, for checking the plumbing with toy weights.
"""
import json, os, re, sys, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):                 # gone from newer torch; the package only uses it as a speed-up
    torch.jit.script = lambda f=None, **k: f if f else (lambda g: g)

REPO, TOY, T0 = "openbmb/VoxCPM2", os.getenv("VOX_MODEL"), time.time()
SEED = 40 + int(os.getenv("GITHUB_RUN_ID", "0")) % 997


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def fetch():
    from huggingface_hub import snapshot_download
    for t in range(4):
        try:
            d = snapshot_download(REPO, local_dir=os.path.expanduser("~/voxcpm2")); break
        except Exception as e:
            log("download:", repr(e)[:150]); time.sleep(20)
    flags = open("/proc/cpuinfo").read()
    c = json.load(open(d + "/config.json"))
    c["dtype"] = "bfloat16" if ("avx512_bf16" in flags or "amx_bf16" in flags) else "float32"      # bf16 crawls on chips without it
    os.path.islink(d + "/config.json") and os.remove(d + "/config.json")
    json.dump(c, open(d + "/config.json", "w"))
    log(re.search(r"model name\s*:\s*(.*)", flags)[1], c["dtype"])
    return d


def judge(path, text, ears, mos, closeness, finished, words, same=None):
    w = ears.words(path)
    got = " ".join(x.word.strip() for x in w)
    secs = len(sf.read(path)[0]) / sf.info(path).samplerate
    gap = max([b.start - a.end for a, b in zip(w, w[1:])] + [w[0].start if w else 9])
    rate = len(words(text)) / max(.1, (w[-1].end - w[0].start) if w else .1)
    sig, bak, ovr = mos(path)
    score = closeness(text, got) - (0 if finished(text, got) else .2) - .15 * max(0, gap - .7) - (.15 if rate > 5.5 or rate < 1.4 else 0) + .22 * min(0, ovr - 3.2) + .05 * max(0, ovr - 3.2)
    if same is not None:                             # .6 and up is the same person in another mood; below that it is somebody else
        score += .8 * min(0, same - .64) + .1 * (same - .7)
    return {"score": round(score, 3), "secs": round(secs, 2), "gap": round(gap, 2), "rate": round(rate, 1), "same": same, "mos": [sig, bak, ovr], "heard": got}


def main():
    jobs, refs, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    if "--shard" in sys.argv:
        i, n = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/"))
        groups = list(dict.fromkeys(j.get("group", j["id"]) for j in jobs))[i::n]
        jobs = [j for j in jobs if j.get("group", j["id"]) in groups]
    os.makedirs(out, exist_ok=True)
    from voxcpm import VoxCPM
    model = VoxCPM.from_pretrained(TOY or fetch(), load_denoiser=False, optimize=False, device="cpu")
    sr = model.tts_model.sample_rate
    log("model ready", sr)
    if not TOY:
        from ears import Ears, closeness, finished, words
        from mos import mos
        from who import Who
        ears, who = Ears(), Who()
    report = []
    stop = float(sys.argv[sys.argv.index("--minutes") + 1]) * 60 if "--minutes" in sys.argv else 9e9
    for j in jobs:
        if time.time() - T0 > stop:
            log("out of time; the rest is for the next run"); break
        ref = None
        if j.get("ref"):
            ref = next((p for p in (f"{out}/{j['ref']}.wav", f"{refs}/{j['ref']}.wav") if os.path.exists(p)), None)
            if not ref:
                log("MISSING reference", j["ref"], "for", j["id"]); continue
        say = re.sub(r"\([^)]*\)\s*", "", j["text"]).strip()
        text = f"({j['style']}){say}" if j.get("style") else say
        best = None
        for take in range(j.get("takes", 3)):
            s, p = time.time(), f"{out}/{j['id']}.take{take}.wav"
            carry = j.get("prompt") and (not j.get("both") or take >= j.get("takes", 3) - 2)
            kw = dict(prompt_wav_path=ref, prompt_text=j["prompt"]) if carry else {}
            text_ = say if kw else text             # carrying on from the clip leaves no room for a style note
            torch.manual_seed(j.get("seed", SEED) + 7 * take)
            wav = model.generate(text=text_, reference_wav_path=ref, cfg_value=j.get("cfg", 2.0), inference_timesteps=j.get("steps", 10),
                                 max_len=12 if TOY else int(6.25 * (len(say.split()) / 1.6 + 5)), retry_badcase=False, **kw)      # 6.25 steps a second
            sf.write(p, np.asarray(wav, np.float32), sr)
            row = {"id": j["id"], "who": j.get("who"), "take": take, "gen_s": round(time.time() - s), **({"score": 1} if TOY else judge(p, say, ears, mos, closeness, finished, words, who.same(ref, p) if ref else None))}
            report.append(row); log(json.dumps(row))
            if best is None or row["score"] > best["score"]:
                best = row
            if row["score"] >= j.get("enough", 1.0) and "--keep" not in sys.argv:
                break
        best["chosen"] = True
        if best["score"] >= .5:
            os.system(f"cp '{out}/{j['id']}.take{best['take']}.wav' '{out}/{j['id']}.wav'")
        if "--keep" not in sys.argv:
            for f in os.listdir(out):
                if f.startswith(j["id"] + ".take"):
                    os.remove(f"{out}/{f}")
    tag = "" if "--shard" not in sys.argv else "_" + sys.argv[sys.argv.index("--shard") + 1].split("/")[0]
    json.dump(report, open(f"{out}/report{tag}.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
