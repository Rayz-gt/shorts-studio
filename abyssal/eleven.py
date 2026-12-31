"""ABYSSAL's lines on ElevenLabs. run.json: {"do":"about","find":[[query, {filters}]]} lists the plan and voices, buying nothing.
{"do":"make","cast":{WHO: voice id},"only":[job ids],"keep":N} acts each scene in one go, cuts it into its lines and checks the words."""
import base64, json, os, re, subprocess, time, urllib.parse as P, urllib.request as U
R = json.load(open("abyssal/run.json")); J = json.load(open("in/jobs.json")); A = "https://api.elevenlabs.io"; H = {"xi-api-key": os.environ["ELEVENLABS_API_KEY"], "Content-Type": "application/json"}


def call(path, body=None):
    for t in range(4):
        try: r = U.urlopen(U.Request(A + path, json.dumps(body).encode() if body is not None else None, H), timeout=600); return json.load(r), dict(r.headers)
        except U.HTTPError as e:
            m = e.read().decode()[:500]; print(path[:60], e.code, m, flush=True)
            if e.code not in (429, 500, 502, 503): raise SystemExit(1) if e.code == 401 else RuntimeError(m)
            time.sleep(15 * (t + 1))
    raise RuntimeError("gave up")


def left():
    try: s = call("/v1/user/subscription")[0]; return s["character_limit"] - s["character_count"], s
    except (RuntimeError, SystemExit) as e: return None, {"error": str(e)}


have, sub = left(); print("plan", {k: sub.get(k) for k in ("tier", "status", "character_count", "character_limit", "can_extend_character_limit", "error")}, flush=True)
if R["do"] == "about":
    o = {"plan": sub, "voices": [], "found": {}}
    for k, f in (("voices", lambda: call("/v2/voices?page_size=100")[0]["voices"]), ("models", lambda: call("/v1/models")[0])):
        try: o[k] = f()
        except RuntimeError as e: o[k] = str(e)
    for q, f in R.get("find", []):
        try: o["found"][q] = [{k: v.get(k) for k in ("name", "voice_id", "public_owner_id", "gender", "age", "accent", "descriptive", "use_case", "category", "description", "usage_character_count_1y", "cloned_by_count", "rate", "free_users_allowed", "preview_url")}
                              for v in call("/v1/shared-voices?" + P.urlencode({"page_size": 12, "search": q, "language": "en", **f}))[0]["voices"]]
        except RuntimeError as e: o["found"][q] = str(e)
    json.dump(o, open("out/about.json", "w")); raise SystemExit

from faster_whisper import WhisperModel
import numpy as np, soundfile as sf
ear = WhisperModel("small.en", device="cpu", compute_type="int8"); W = lambda t: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\[[^\]]*\]", "", t).lower()).split()


def off(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return round(d[-1] / max(len(a), 1), 2)


rep = []
for j in J:
    if R.get("only") and j["id"] not in R["only"]: continue
    cost = sum(len(t["text"]) for t in j["turns"])
    if have is not None and have - cost < R.get("keep", 200): print("not enough characters left for", j["id"], have, cost); continue
    try:
        o, h = call("/v1/text-to-dialogue/with-timestamps?output_format=" + R.get("format", "mp3_44100_128"),
                    {"model_id": R.get("model", "eleven_v4"), "inputs": [{"text": t["text"], "voice_id": R["cast"][t["who"]]} for t in j["turns"]], "settings": {"stability": R.get("stability", 0.5)}, "seed": R.get("seed", 7)})
    except RuntimeError as e: print("FAILED", j["id"], e, flush=True); continue
    now, _ = left(); print(j["id"], "characters", cost, "charged", None if None in (now, have) else have - now, {k: v for k, v in h.items() if "cost" in k.lower() or "character" in k.lower()}, "left", now, flush=True); have = now
    p = f"out/{j['id']}"; open(p + ".mp3", "wb").write(base64.b64decode(o.pop("audio_base64"))); json.dump({"job": j, **o}, open(p + ".json", "w"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", p + ".mp3", "-ac", "1", "-ar", "16000", "/tmp/a.wav"], check=True); y = sf.read("/tmp/a.wav", dtype="float32")[0]
    seg = {}
    for s in o["voice_segments"]: a = seg.setdefault(s["dialogue_input_index"], [9e9, 0]); a[0] = min(a[0], s["start_time_seconds"]); a[1] = max(a[1], s["end_time_seconds"])
    for i, t in enumerate(j["turns"]):
        a, b = seg.get(i, (0, 0)); z = y[int(a * 16000):int(b * 16000)]; said = " ".join(x.text for x in ear.transcribe(z, beam_size=3, language="en")[0]).strip() if len(z) > 1600 else ""
        rep.append({"job": j["id"], "i": i, "key": t["key"], "start": a, "end": b, "wer": off(W(t["text"]), W(said)), "said": said})
        if rep[-1]["wer"] > .15: print("  CHECK", t["key"][:80], "|", said[:80], flush=True)
json.dump(rep, open("out/rep.json", "w")); print("lines", len(rep), "to check", sum(r["wer"] > .15 for r in rep))
