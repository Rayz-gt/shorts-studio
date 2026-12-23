"""Character shaping and final polish for every line, plus word timings for the captions.

usage: python pipeline/finish_voices.py EPISODE.json TAKES_DIR OUT_DIR [--words] [--alts] [--skip-missing]
TAKES_DIR has <line id>.flac from Dia (after the mic restoration). OUT_DIR gets <line id>.wav, ready to render.
--skip-missing drops up to two lines that could not be voiced, so a stubborn line never costs a day.
--words needs faster-whisper; without it captions are timed by word length.
"""
import difflib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

FX = {   # pitch and speed that turn an ordinary reader into the character; formant=shifted makes the "body" bigger or smaller too
    "none": "",
    "deep": "rubberband=pitch=0.90:tempo=1.05:formant=shifted,bass=g=3:f=130",
    "posh": "rubberband=pitch=1.04:tempo=0.98",
    "bright": "rubberband=pitch=1.09:tempo=1.04",
    "quick": "rubberband=pitch=1.05:tempo=1.12",
    "wired": "rubberband=pitch=1.20:tempo=1.10:formant=shifted,vibrato=f=7:d=0.10",
    "small": "rubberband=pitch=1.34:tempo=0.95:formant=shifted",
    "smooth": "rubberband=pitch=0.93:tempo=0.97:formant=shifted,bass=g=2:f=140",
    "lid": "rubberband=pitch=0.82:tempo=0.96:formant=shifted,bass=g=4:f=110,aecho=0.8:0.55:38|71:0.22|0.13",
}
TRIM = ("silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.04,areverse,"
        "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.10,areverse,"
        "silenceremove=stop_periods=-1:stop_duration=0.55:stop_threshold=-38dB:stop_silence=0.35")
POLISH = ("highpass=f=75,equalizer=f=3400:t=q:w=1.2:g=2,acompressor=threshold=-19dB:ratio=2.4:attack=8:release=110:makeup=2,"
          "loudnorm=I=-15:TP=-1.5:LRA=11,alimiter=limit=0.94,afade=t=in:d=0.008")


def one(src, dst, fx):
    chain = ",".join(x for x in ("aresample=48000", TRIM, FX[fx], POLISH) if x)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-af", chain, "-ar", "48000", dst], check=True)


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def times(ears, wav, text):
    """Line the script's words up with what Whisper heard, and fill the gaps evenly. The script's spelling always wins."""
    toks = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", text)).split()
    heard = ears.words(wav)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav], capture_output=True, text=True).stdout)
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
    v = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "season", "voices.json")))
    os.makedirs(out, exist_ok=True)
    lines = [l for s in ep["shots"] for l in s.get("lines", [])]
    jobs = [(f"{src}/{l['id']}{x}.flac", f"{out}/{l['id']}{x}.wav", v[l["who"]]["fx"]) for l in lines for x in ("", "_alt")
            if (not x or "--alts" in sys.argv) and os.path.exists(f"{src}/{l['id']}{x}.flac")]
    missing = [l["id"] for l in lines if not os.path.exists(f"{src}/{l['id']}.flac")]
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
            t = times(m, f"{out}/{l['id']}.wav", l["text"])
            if t:
                json.dump(t, open(f"{out}/{l['id']}.words.json", "w"))
            print(l["id"], "timed" if t else "timing fell back to length")
    print(len(jobs), "voices finished")


if __name__ == "__main__":
    main()
