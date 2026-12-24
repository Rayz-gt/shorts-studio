"""Act every line with Qwen3-TTS VoiceDesign (Apache 2.0), carry it into the character's one voice with Chatterbox VC (MIT), keep the best take.
usage: act.py make|convert|judge SHARD SHARDS      in/jobs.json: [{id, who, voice, how, text, takes, seed}], in/refs/WHO.wav once a cast is chosen"""
import glob, json, os, sys, time
mode, s, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
jobs, T0 = json.load(open("in/jobs.json"))[s::n], time.time()
clone = os.path.isdir("in/model")  # spoken natively in a character's own voice, nothing swapped
cast = not os.path.isdir("in/refs") and not clone


def log(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def make():
    import soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    if clone:
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32); log("ready"); seen = {}
        for j in jobs:
            for t in range(j["takes"]):
                k, said = j["like"][t % len(j["like"])]
                if k not in seen: seen[k] = m.create_voice_clone_prompt(ref_audio=sf.read(f"in/model/{k}.flac", dtype="float32"), ref_text=said, x_vector_only_mode=False)
                torch.manual_seed(j["seed"] + t)
                y, sr = m.generate_voice_clone(text=j["text"], language="English", voice_clone_prompt=seen[k], max_new_tokens=int(12.5 * (len(j["text"].split()) / 1.3 + 4)))
                sf.write(f"out/{j['id']}.{t}.wav", y[0], sr)
            log(j["id"])
        return
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
    log("ready")
    for j in jobs:
        for t in range(j.get("takes", 5)):
            torch.manual_seed(j.get("seed", 900) + t)
            y, sr = m.generate_voice_design(text=j["text"], language="English", instruct=f"Voice: {j['voice']}. Acting: {j['how']}. Real, natural film acting, never announcer-like.",
                                            max_new_tokens=int(12.5 * (len(j["text"].split()) / 1.3 + 4)))
            sf.write(f"out/{j['id']}.{t}.wav", y[0], sr)
        log(j["id"])


def convert():
    import soundfile as sf
    from chatterbox.vc import ChatterboxVC
    m = ChatterboxVC.from_pretrained("cpu"); now = None
    for j in sorted(jobs, key=lambda j: j["who"]):
        if j["who"] != now:
            now = j["who"]; m.set_target_voice(f"in/refs/{now}.wav")
        for p in sorted(glob.glob(f"out/{j['id']}.?.wav")):
            y = m.generate(p); sf.write(p[:-4] + "v.wav", y.squeeze().numpy(), m.sr)
        log("converted", j["id"])


def movement(p):
    import librosa, numpy as np
    y = librosa.load(p, sr=16000)[0]
    f = librosa.pyin(y, fmin=60, fmax=600, sr=16000, frame_length=1024, hop_length=256)[0]; f = f[~np.isnan(f)]
    r = librosa.feature.rms(y=y)[0]; r = 20 * np.log10(r[r > r.max() * .03])
    span = lambda v, a=10, b=90: round(float(np.percentile(v, b) - np.percentile(v, a)), 1)
    return {"secs": round(len(y) / 16000, 2), "hz": round(float(np.median(f))) if len(f) else 0, "pitch": span(12 * np.log2(f)) if len(f) > 9 else 0, "loud": span(r)}


def judge():
    from ears import Ears, closeness, finished, words
    from mos import mos
    from who import Who
    ears, who, rows = Ears(), Who(), []
    for j in jobs:
        mine = []
        for p in sorted(glob.glob(f"out/{j['id']}.*.wav")):
            name = os.path.basename(p)[:-4]
            if not cast and not clone and not name.endswith("v"): continue
            try:
                w = ears.words(p); got = " ".join(x.word.strip() for x in w); ovr = mos(p)[2]
                gap = max([b.start - a.end for a, b in zip(w, w[1:])] + [0])
                rate = len(words(j["text"])) / max(.1, w[-1].end - w[0].start) if w else 9
                row = {"id": j["id"], "take": name, "words": round(closeness(j["text"], got), 2), "end": finished(j["text"], got), "mos": ovr, "gap": round(gap, 2), "rate": round(rate, 1), **movement(p), "heard": got,
                       "at": [[x.word.strip(), round(x.start, 2), round(x.end, 2)] for x in w]}
                row["same"] = None if cast else round(sum(who.same(f"in/model/{k}.flac", p) for k, _ in j["like"]) / len(j["like"]), 2) if clone else who.same(f"in/refs/{j['who']}.wav", p)
                # Right words first, then the right person, then a voice that moves, then cleanness.
                row["score"] = round(row["words"] - (0 if row["end"] else .15) + .8 * min(0, (row["same"] or 1) - .62) + .02 * min(row["pitch"], 9) + .12 * (ovr - 3) - .1 * max(0, gap - 1.1) - (.2 if rate > 5 or rate < 1.1 else 0), 3)
                mine.append(row)
            except Exception as e:
                log("judge", name, repr(e)[:150])
        rows += mine
        if mine and not cast:
            best = max(mine, key=lambda r: r["score"]); best["chosen"] = True
            keep = {best["take"]} if clone else {best["take"], best["take"][:-1]}
            runner = sorted(mine, key=lambda r: -r["score"])[1:2]
            keep |= {r["take"] for r in runner}
            for p in glob.glob(f"out/{j['id']}.*.wav"):
                if os.path.basename(p)[:-4] not in keep: os.remove(p)
    json.dump(rows, open(f"out/rate{s}.json", "w"), indent=0)


{"make": make, "convert": convert, "judge": judge}[mode]()
