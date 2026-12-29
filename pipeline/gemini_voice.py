"""Lay an episode out as whole scenes for Google's Gemini voices, and cut the finished recordings into lines.

usage: python pipeline/gemini_voice.py takes EPISODE.json TAKES.json      the recordings to make on aistudio.google.com/generate-speech
       python pipeline/gemini_voice.py split EPISODE.json WHOLE OUT       WHOLE/<take id>.ogg -> OUT/<line id>.flac

The recordings are made by Claude on Google's own page, a batch at a time, because the free plan of the API is closed to this account.
A line's words are in "text"; "say" is the same line with Gemini's sound tags (<gasp>, <scream>, <laugh>) and "style" is how it is said.
"take" groups lines into one recording. Two people at most fit in one, so without it a new recording starts at the third voice.
"""
import difflib, json, os, sys
import numpy as np, soundfile as sf

CAST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "season", "gemini_voices.json")))
NAMES = "Krispin, Nana Peel, Dent, Margo, Skye, Tally, Watts, Button, Pepper, The Lid, Gary, Bin Night"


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


def key(group):
    return f"{group[0]['id']}-{group[-1]['id']}"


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
        n = len(words(l["text"]))
        if hits.get(k, 0) < (1 if n < 4 else .6 * n):
            return None, f"{l['id']}: heard {hits.get(k, 0)} of {len(words(l['text']))} words"
    edge = [0.0] + [quietest(y, sr, last[k], first[k + 1]) for k in range(len(group) - 1)] + [len(y) / sr]
    return [y[int(a * sr):int(b * sr)] for a, b in zip(edge, edge[1:])], ""


def split(ep, whole, out):
    """Cut the whole recordings in WHOLE into OUT/<line id>.flac. Says which ones have to be recorded again."""
    from ears import Ears
    ears, left = Ears(), []
    os.makedirs(out, exist_ok=True)
    for g in plan(ep):
        name = "+".join(l["id"] for l in g)
        path = next((f"{whole}/{key(g)}{e}" for e in (".ogg", ".flac", ".wav") if os.path.exists(f"{whole}/{key(g)}{e}")), None)
        if not path:
            if not all(os.path.exists(f"{out}/{l['id']}.flac") for l in g):
                left.append(f"{name} (not recorded)")
            continue
        y, sr = sf.read(path, dtype="float32")
        by_hand = ep.get("cuts", {}).get(key(g))                  # seconds between the lines, for a shout Whisper cannot make out
        if by_hand:
            edge = [0.0, *by_hand, len(y) / sr]
            assert len(edge) == len(g) + 1, name
            bits, why = [y[int(a * sr):int(b * sr)] for a, b in zip(edge, edge[1:])], "cut by hand"
        else:
            bits, why = cut(y, sr, ears.words(path, NAMES), g)
        print(name, f"{len(y) / sr:.1f} s", why or "good")
        if not bits:
            left.append(f"{name} ({why})")
            continue
        for l, b in zip(g, bits):
            sf.write(f"{out}/{l['id']}.flac", b, sr)
            print("  ", l["id"], f"{len(b) / sr:.1f} s")
    print("all there" if not left else "record again: " + "; ".join(left))
    json.dump({"left": left}, open(f"{out}/report.json", "w"))


def takes(ep):
    """The recordings laid out for Google's speech page: one block per line, each with its voice, words and style."""
    style = lambda l: " ".join(x for x in (CAST[l["who"]]["who"], l.get("style", "").rstrip(".") + ".", CAST["_real"]) if x != ".")
    return [{"id": key(g), "blocks": [{"voice": CAST[l["who"]]["voice"], "text": l.get("say", l["text"]), "style": style(l)} for l in g]} for g in plan(ep)]


if __name__ == "__main__":
    episode = json.load(open(sys.argv[2]))
    if sys.argv[1] == "takes":
        json.dump(takes(episode), open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
    else:
        split(episode, sys.argv[3], sys.argv[4])
