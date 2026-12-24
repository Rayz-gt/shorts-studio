"""Record an episode with Google's Gemini voices, whole scenes at a time, and cut them into lines.

usage: python pipeline/gemini_voice.py plan  EPISODE.json                 which lines are recorded together
       python pipeline/gemini_voice.py record EPISODE.json OUT [MAX]       records what OUT does not have yet, at most MAX requests

A line's words are in "text"; "say" is the same line with Gemini's sound tags (<gasp>, <scream>, |mhm| for a listener's reaction)
and "style" is how it is said. "take" groups lines into one recording. Two people at most fit in one, so without it a new
recording starts at the third voice. Free plan: about 10 recordings a day, so anything left over waits for the next run (exit code 4).
"""
import base64, difflib, io, json, os, re, sys, time, urllib.error, urllib.request
import numpy as np, soundfile as sf

MODEL = "gemini-3.8-flash-tts"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
CAST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "season", "gemini_voices.json")))


class Limit(Exception):
    """Today's free recordings are used up."""


def lines(ep):
    return [l for s in ep["shots"] for l in s.get("lines", [])]


def plan(ep):
    """[[line, ...], ...]: every inner list is one recording, with one or two voices."""
    named, out, run = {}, [], None
    for l in lines(ep):
        if l.get("take"):
            if l["take"] not in named:
                named[l["take"]] = []
                out.append(named[l["take"]])
            named[l["take"]].append(l)
            continue
        if run is None or len({x["who"] for x in run} | {l["who"]}) > 2:
            run = []
            out.append(run)
        run.append(l)
    for g in out:
        assert len({l["who"] for l in g}) <= 2, "more than two voices in " + ", ".join(l["id"] for l in g)
    return out


def request(group):
    who = list(dict.fromkeys(l["who"] for l in group))
    voice = lambda w: {"prebuiltVoiceConfig": {"voiceName": CAST[w]["voice"]}}
    style = lambda l: " ".join(x for x in (CAST[l["who"]]["who"], l.get("style", "").rstrip(".") + ".", CAST["_real"]) if x != ".")
    parts = [{"text": l.get("say", l["text"]), "speech_metadata": {"style": style(l), **({"speaker": l["who"]} if len(who) > 1 else {})}} for l in group]
    speech = {"voiceConfig": voice(who[0])} if len(who) == 1 else {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [{"speaker": w, "voiceConfig": voice(w)} for w in who]}}
    return {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": speech}}


def ask(body, key):
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        d = json.load(urllib.request.urlopen(r, timeout=300))
    except urllib.error.HTTPError as e:
        why = e.read().decode(errors="replace")[:600].replace(key, "***")
        if e.code in (400, 401, 402, 403, 404, 429):                   # used up, or refused: asking again today would not help
            raise Limit(f"HTTP {e.code}: {why}")
        raise RuntimeError(f"HTTP {e.code}: {why}")
    part = next((p["inlineData"] for c in d.get("candidates", []) for p in c.get("content", {}).get("parts", []) if "inlineData" in p), None)
    if not part:
        raise RuntimeError("no sound came back: " + json.dumps(d)[:300])
    raw = base64.b64decode(part["data"])
    if raw[:4] == b"RIFF":
        y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return y.mean(1), sr
    return np.frombuffer(raw, "<i2").astype(np.float32) / 32768, int((re.search(r"rate=(\d+)", part.get("mimeType", "")) or [0, 24000])[1])


def quietest(y, sr, a, b):
    """The middle of the longest quiet stretch between two moments, or the single quietest spot if nobody pauses."""
    a, b = max(0, a), min(len(y) / sr, b)
    if b - a < .03:
        return (a + b) / 2
    n = int(.01 * sr)
    e = np.array([np.sqrt(np.mean(y[i:i + n] ** 2)) for i in range(int(a * sr), max(int(b * sr) - n, int(a * sr) + 1), n)])
    low, best, start = e <= max(e.min() * 2, .004), (0, int(e.argmin())), None
    for i, q in enumerate(list(low) + [False]):
        if q and start is None:
            start = i
        if not q and start is not None:
            best, start = max(best, (i - start, (start + i) // 2)), None
    return a + (best[1] + .5) * .01


def cut(y, sr, heard, group):
    """One stretch of sound per line. heard: Whisper's words with times. None if a line can't be found in it."""
    from ears import words
    want = [(k, w) for k, l in enumerate(group) for w in words(l["text"])]
    got = [(w, h.start, h.end) for h in heard for w in words(h.word)]
    first, last, hits = {}, {}, {}
    for a, b, n in difflib.SequenceMatcher(None, [w for _, w in want], [g[0] for g in got], autojunk=False).get_matching_blocks():
        for i in range(n):
            k = want[a + i][0]
            first.setdefault(k, got[b + i][1]); last[k] = got[b + i][2]; hits[k] = hits.get(k, 0) + 1
    for k, l in enumerate(group):
        if hits.get(k, 0) < max(1, .6 * len(words(l["text"]))):
            return None, f"{l['id']}: heard {hits.get(k, 0)} of {len(words(l['text']))} words"
    edge = [0.0] + [quietest(y, sr, last[k], first[k + 1]) for k in range(len(group) - 1)] + [len(y) / sr]
    return [y[int(a * sr):int(b * sr)] for a, b in zip(edge, edge[1:])], ""


def record(ep, out, most):
    from ears import Ears
    key, ears, used, left = os.environ["GEMINI_API_KEY"].strip(), None, 0, []
    os.makedirs(out, exist_ok=True)
    for g in plan(ep):
        name = "+".join(l["id"] for l in g)
        if all(os.path.exists(f"{out}/{l['id']}.flac") for l in g):
            continue
        done, why = False, "today's recordings are used up"
        for t in range(2):
            if used >= most:
                break
            if used:
                time.sleep(21)                                 # the free plan takes three a minute
            try:
                used += 1
                y, sr = ask(request(g), key)
            except Limit as e:
                why = str(e); used -= 1; most = 0; print("Google said no:", why); break      # a refusal records nothing and uses nothing up
            except Exception as e:
                why = str(e); print(name, "failed:", why); continue
            tmp = f"{out}/_whole.wav"
            sf.write(tmp, y, sr)
            ears = ears or Ears()
            bits, why = cut(y, sr, ears.words(tmp), g)
            os.remove(tmp)
            print(name, f"{len(y) / sr:.1f} s", why or "good")
            if bits:
                for l, b in zip(g, bits):
                    sf.write(f"{out}/{l['id']}.flac", b, sr)
                done = True
                break
        if not done:
            left.append(f"{name} ({why})")
    print("used", used, "requests;", "all recorded" if not left else "still to do: " + "; ".join(left))
    json.dump({"used": used, "left": left}, open(f"{out}/report.json", "w"))
    return 4 if left else 0


def takes(ep):
    """The same recordings, laid out for Google's own page: one block per line, each with its voice, words and style."""
    out = []
    for g in plan(ep):
        parts = request(g)["contents"][0]["parts"]
        out.append({"id": "+".join(l["id"] for l in g), "blocks": [{"voice": CAST[l["who"]]["voice"], "text": p["text"], "style": p["speech_metadata"]["style"]} for l, p in zip(g, parts)]})
    return out


if __name__ == "__main__":
    episode = json.load(open(sys.argv[2]))
    if sys.argv[1] == "takes":
        json.dump(takes(episode), open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
        sys.exit()
    if sys.argv[1] == "plan":
        for g in plan(episode):
            print(" + ".join(f"{l['id']}:{l['who']}" for l in g))
    else:
        sys.exit(record(episode, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 9))
