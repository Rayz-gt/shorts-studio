"""Speak each line with ZONOS3-Mini (Apache 2.0) on its local server and measure every take.
in/jobs.json: [{id, voice, text, controls, spans: [[words, controls]], hold, rate, takes, seed}]    usage: say.py SHARD SHARDS"""
import json, re, subprocess, sys, time, urllib.request as U
s, n = int(sys.argv[1]), int(sys.argv[2]); A = "http://127.0.0.1:1919"; T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
get = lambda p: json.load(U.urlopen(A + p, timeout=60))
for _ in range(120):
    try: V = get("/v2/speakers")["speakers"]; break
    except Exception: time.sleep(1)
if s == 0: json.dump({"voices": V, "controls": get("/v2/controls"), "can": get("/v2/capabilities")}, open("out/about.json", "w"))
name = {re.split(r"[_ ]", str(v.get("name") or v.get("label") or v["id"]).split("/")[-1])[0]: v["id"] for v in V}
log("voices", name)
from faster_whisper import WhisperModel
import librosa, numpy as np
ear = WhisperModel("small.en", device="cpu", compute_type="int8"); W = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).split()


def wer(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return round(d[-1] / max(len(a), 1), 2)


rep = []
for j in json.load(open("in/jobs.json"))[s::n]:
    for t in range(j.get("takes", 3)):
        q = {"text": j["text"], "stream": False, "format": "wav", "seed": j.get("seed", 100) + t, "decoder": "full_mr", "speaker_embedding_id": name[j["voice"]],
             "speaker_mode": "embedding", "controls": j["controls"], "steer_hold": j.get("hold", 0.7)}
        sp = [{"start": j["text"].index(w), "end": j["text"].index(w) + len(w), "controls": c} for w, c in j.get("spans", [])]
        if sp: q["control_spans"] = sp
        if j.get("rate"): q["condition_values"] = {"speaking_rate": j["rate"]}
        f = f"out/{j['id']}.{t}"
        try:
            t1 = time.time(); b = U.urlopen(U.Request(A + "/v2/generate", json.dumps(q).encode(), {"Content-Type": "application/json"}), timeout=400).read()
        except U.HTTPError as e: log(j["id"], e.code, e.read()[:400]); break
        except Exception as e: log(j["id"], repr(e)); break
        open("/tmp/x.wav", "wb").write(b); took = time.time() - t1
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "/tmp/x.wav", "-c:a", "flac", f + ".flac"], check=True)
        y = librosa.load("/tmp/x.wav", sr=16000)[0]; said = " ".join(x.text for x in ear.transcribe(y, beam_size=3, language="en")[0]).strip()
        f0 = librosa.pyin(y, fmin=60, fmax=700, sr=16000, frame_length=1024, hop_length=256)[0]; f0 = f0[~np.isnan(f0)]; m = f0.size > 9
        rep.append({"id": j["id"], "take": t, "secs": round(len(y) / 16000, 1), "wer": wer(W(j["text"]), W(said)), "hz": int(np.median(f0)) if m else 0,
                    "span": round(float(12 * np.log2(np.percentile(f0, 90) / np.percentile(f0, 10))), 1) if m else 0, "said": said, "took": round(took, 1)})
        log(rep[-1])
json.dump(rep, open(f"out/rep{s}.json", "w"))
