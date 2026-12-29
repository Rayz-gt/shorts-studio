"""Is this episode built the way the feeds reward? Run after the voices are timed, before rendering.

usage: python pipeline/algo_check.py EPISODE.json LINES_DIR
Hard rules stop the episode (exit 1); soft ones are only printed. Numbers and sources are in season/PLAYBOOK.md.
"""
import numpy as np
import json, sys
import episode as E
import gary


def dinner(shots):
    """When something happens while Gary eats: the scream, the bite, the chewing, the burp. Loud, and the best bit, so never dead air."""
    return [s["gary"]["eat"] + x for s in shots if s.get("gary") and s["gary"]["eat"] is not None
            for x in (gary.INHALE - .1, gary.BITE, gary.BITE + .33, gary.BITE + .66, gary.BURP, gary.BURP + .5)]


def longest_silence(lines, noises):
    """Seconds without a voice, measured on the sound itself: a laugh or a gasp has no words, but it is not dead air."""
    heard = list(noises)
    for l in lines:
        y = np.abs(E.load_wav(l["wav"])); n = E.SR // 20
        heard += [l["start"] + k * .05 for k in np.flatnonzero(y[: len(y) // n * n].reshape(-1, n).max(1) > .03)]
    return max([b - a - .05 for a, b in zip(sorted(heard), sorted(heard)[1:])] + [0])


def check(ep, vdir):
    shots, _, total = E.plan(ep, vdir)
    lines = [l for s in shots for l in s.get("lines", [])]
    words = [(l["start"] + g["start"], l["start"] + g["end"]) for l in lines for g in l["caps"]]
    sting = next((s["start"] for s in shots if s["kind"] == "sting"), 0)
    news = sorted({s["start"] for s in shots} | {x for s in shots for x in s.get("lands", {}).values()} | {l["start"] for l in lines} | {total})
    quiet = longest_silence(lines, dinner(shots))
    first = 0.0 if shots[0].get("gary") and shots[0]["gary"].get("secret") and words[0][0] <= 2.6 else words[0][0]      # opening on the bite: somebody is already screaming in frame one
    still = max(b - a for a, b in zip(news, news[1:]))
    low, high, good = (24, 62, (30, 55)) if ep.get("short") else (62, 95, (65, 86))          # the in-between shorts are for being found, not for earning
    hard = [(low <= total <= high, f"runs {total:.0f} s, allowed {low} to {high}" + ("" if ep.get("short") else " (TikTok pays over 60, people leave past about 90)")),
            (first <= 1.0, f"first {'scream' if first < words[0][0] else 'word'} at {first:.1f} s, first word at {words[0][0]:.1f} s"),
            (quiet <= 3.5, f"longest silence {quiet:.1f} s")]
    soft = [(good[0] <= total <= good[1], "length in the sweet spot"), (bool(ep.get("hook") or shots[0].get("say")), "hook text on screen"), (0 < sting <= 13, f"title at {sting:.0f} s, after the hook"),
            (still <= 9.5, f"something new at least every {still:.0f} s"), (quiet <= 2.2, "no dead air"), ("?" in " ".join(ep.get("end_card", [])), "ends on a question to comment on")]
    for kind, rules in (("MUST", hard), ("nice", soft)):
        for ok, say in rules:
            print(f"  {'ok ' if ok else 'BAD' if kind == 'MUST' else 'hmm'} {kind}: {say}")
    return all(ok for ok, _ in hard)


if __name__ == "__main__":
    sys.exit(0 if check(json.load(open(sys.argv[1])), sys.argv[2]) else "this episode would not hold people; not rendering it")
