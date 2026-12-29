"""Final polish for every line, plus word timings for the captions.

usage: python pipeline/finish_voices.py EPISODE.json TAKES_DIR OUT_DIR [--words] [--skip-missing]
TAKES_DIR has <line id>.flac from gemini_voice.py. OUT_DIR gets <line id>.wav, ready to render.
--skip-missing drops up to two lines that could not be voiced, so a stubborn line never costs a day.
--words needs faster-whisper; without it captions are timed by word length.
"""
import difflib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf
from ears import load16

TRIM = ("silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.04,areverse,"
        "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.10,areverse,"
        "silenceremove=stop_periods=-1:stop_duration=0.55:stop_threshold=-38dB:stop_silence=0.35")
POLISH = ("highpass=f=75,equalizer=f=300:t=q:w=1:g=-2,equalizer=f=3600:t=q:w=1:g=2,acompressor=threshold=-19dB:ratio=2.2:attack=8:release=110:makeup=2,"
          "loudnorm=I=-15:TP=-1.5:LRA=11,alimiter=limit=0.94,afade=t=in:d=0.008")


def one(src, dst, extra):
    """No pitch tricks: the voice is already the character. Only `extra` from gemini_voices.json (the Lid's room echo) is added."""
    chain = ",".join(x for x in ("aresample=48000", TRIM, extra, POLISH) if x)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-af", chain, "-ar", "48000", dst], check=True)


def tighten(ears, wav, longest=.32, keep=(.14, .10)):
    """Cut the dead air a voice model leaves before the first word and between words. Returns the seconds removed.
    Whisper says where the words are, so a gap of silence or room noise goes; a gasp, a laugh or a breath stays."""
    y, sr = sf.read(wav, dtype="float32")
    w = ears.words(wav)
    if not w:
        return 0
    loud = np.sqrt(np.mean(np.concatenate([y[int(x.start * sr):int(x.end * sr) + 1] for x in w]) ** 2)) + 1e-6
    cuts = [(0, w[0].start - .07)] + [(a.end + keep[0], b.start - keep[1]) for a, b in zip(w, w[1:]) if b.start - a.end > longest]
    cuts += [(w[-1].end + .35, len(y) / sr)]
    parts, at, gone = [], 0, 0.0
    for a, b in cuts:
        i, j = max(at, int(a * sr)), int(b * sr)
        if j - i < .04 * sr or (np.sqrt(np.mean(y[i:j] ** 2)) > loud * .12):
            continue
        parts.append(y[at:i]); at = j; gone += (j - i) / sr
    parts.append(y[at:])
    parts, f = [q for q in parts if len(q)], int(.008 * sr)
    for q in parts:                                            # a hair of fade at every join, so nothing clicks
        n = min(f, len(q) // 2)
        q[:n] *= np.linspace(0, 1, n); q[len(q) - n:] *= np.linspace(1, 0, n)
    if gone:
        sf.write(wav, np.concatenate(parts), sr)
    return gone


def hush(wav, spans, keep):
    """No pause longer than `keep` seconds, anywhere, gasps and laughs included. Returns the word timings moved to match."""
    y, sr = sf.read(wav, dtype="float32")
    h = sr // 100
    e = np.array([np.sqrt(np.mean(y[i:i + h] ** 2)) for i in range(0, len(y), h)])
    still = np.convolve(e < np.percentile(e, 90) * .05, np.ones(3), "same") > 0          # 26 dB under the voice
    still &= e < np.percentile(e, 90) * .09
    cuts, a = [], None
    for i, q in enumerate(np.append(still, False)):
        if q and a is None:
            a = i
        elif not q and a is not None:
            room = 0 if a == 0 else keep
            if (i - a) / 100 > room + .03:
                cuts.append((a / 100 + room * .55, i / 100 - room * .45))
            a = None
    parts, at, f = [], 0, int(.006 * sr)
    for a, b in cuts:
        parts.append(y[at:int(a * sr)]); at = int(b * sr)
    parts = [q.copy() for q in parts + [y[at:]] if len(q)]
    for q in parts:
        n = min(f, len(q) // 2); q[:n] *= np.linspace(0, 1, n); q[len(q) - n:] *= np.linspace(1, 0, n)
    sf.write(wav, np.concatenate(parts), sr)
    move = lambda x: x - sum(min(max(0, x - a), b - a) for a, b in cuts)
    return spans and [[round(move(a), 3), round(move(b), 3)] for a, b in spans]


def part(wav, spans, full, text, lead=.05, tail=.16):
    """Keep only `text` out of a recording that says `full`. Cuts in the silence next to the words. Returns the new word timings."""
    a, b = [norm(t) for t in full.split()], [norm(t) for t in text.split()]
    k = next(i for i in range(len(a) - len(b) + 1) if a[i:i + len(b)] == b)
    y, sr = sf.read(wav, dtype="float32")
    lo = max(spans[k - 1][1] if k else 0, spans[k][0] - lead) if k else 0
    e = k + len(b)
    hi = min(spans[e][0] - .02, spans[e - 1][1] + tail) if e < len(spans) else len(y) / sr
    q, f = y[int(lo * sr):int(hi * sr)].copy(), int(.012 * sr)
    q[:f] *= np.linspace(0, 1, f); q[-f * 2:] *= np.linspace(1, 0, f * 2)
    sf.write(wav, q, sr)
    return [[round(x - lo, 3) for x in w] for w in spans[k:e]]


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def times(ears, wav, text):
    """Line the script's words up with what Whisper heard, and fill the gaps evenly. The script's spelling always wins."""
    toks = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", text)).split()
    heard = ears.words(wav)
    dur = len(load16(wav)) / 16000
    got = [None] * len(toks)
    for a, b, n in difflib.SequenceMatcher(None, [norm(t) for t in toks], [norm(h.word) for h in heard], autojunk=False).get_matching_blocks():
        for k in range(n):
            got[a + k] = [heard[b + k].start, heard[b + k].end]
    if sum(g is not None for g in got) < len(toks) * .5:
        return None
    i = 0
    while i < len(toks):
        if got[i] is None:
            j = i
            while j < len(toks) and got[j] is None:
                j += 1
            a = got[i - 1][1] if i else (heard[0].start if heard else 0)
            b = got[j][0] if j < len(toks) else max(a + .15 * (j - i), min(dur, heard[-1].end))
            for k in range(i, j):
                got[k] = [a + (b - a) * (k - i) / (j - i), a + (b - a) * (k - i + 1) / (j - i)]
            i = j
        i += 1
    return [[round(x, 3) for x in g] for g in got]


def main():
    ep, src, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    v = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "season", "gemini_voices.json")))
    os.makedirs(out, exist_ok=True)
    lines = [l for s in ep["shots"] for l in s.get("lines", [])]
    pace = lambda l: l.get("pace") or ep.get("pace", {}).get(l["who"], ep.get("pace", {}).get("*", 1))      # a little faster than recorded, same pitch
    fx = lambda l: ",".join(x for x in (f"atempo={pace(l)}" if pace(l) != 1 else "", v[l["who"]].get("fx", "")) if x)
    take = lambda l: f"{src}/{l.get('src', l['id'])}.flac"      # "src": this line is a piece of another recording, whose whole text is in "full"
    jobs = [(take(l), f"{out}/{l['id']}.wav", fx(l)) for l in lines if os.path.exists(take(l))]
    missing = [l["id"] for l in lines if not os.path.exists(take(l))]
    if missing and "--skip-missing" in sys.argv and len(missing) <= 2:
        print("going out without:", ", ".join(missing))
        for s in ep["shots"]:
            if "lines" in s:
                s["lines"] = [l for l in s["lines"] if l["id"] not in missing]
        ep["shots"] = [s for s in ep["shots"] if s.get("lines") or "lines" not in s]
        json.dump(ep, open(sys.argv[1], "w"), indent=1)
        lines, missing = [l for l in lines if l["id"] not in missing], []
    if missing:
        sys.exit("no voice for: " + ", ".join(missing))
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        list(ex.map(lambda j: one(*j), jobs))
    if "--words" in sys.argv:
        from ears import Ears
        m = Ears()
        for l in lines:
            cut = tighten(m, f"{out}/{l['id']}.wav", *((.17, (.07, .06)) if l.get("tight") else ()))
            t = times(m, f"{out}/{l['id']}.wav", l.get("full", l["text"]))
            if l.get("full"):
                if not t:
                    sys.exit(f"{l['id']}: cannot find its words in the recording, so it cannot be cut out")
                t = part(f"{out}/{l['id']}.wav", t, l["full"], l["text"])
            if l.get("tight"):
                t = hush(f"{out}/{l['id']}.wav", t, l["tight"] if isinstance(l["tight"], float) else .09)
            if t:
                json.dump(t, open(f"{out}/{l['id']}.words.json", "w"))
            print(l["id"], "timed" if t else "timing fell back to length", f"({cut:.2f} s of dead air cut)" if cut > .1 else "")
    print(len(jobs), "voices finished")


if __name__ == "__main__":
    main()
