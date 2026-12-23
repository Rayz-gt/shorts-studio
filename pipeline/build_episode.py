"""Turn the season script plus the votes so far into one day's episode file.

usage: python pipeline/build_episode.py DAY season/state.json OUT.json
state.json: {"out": [{"who": "dent", "day": 3, "votes": 41, "total": 90, "how": "votes"}], ...}
Shots whose people have been voted out drop away, and their fallbacks step in. Day 1 is hand-placed in season/ep001.json.
"""
import hashlib, json, os, random, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "season")
ALL = ["krispin", "nana_peel", "dent", "margo", "skye", "tally", "watts", "button", "pepper"]
AIM = 74                       # seconds. TikTok only pays for videos over a minute; past about 85 people swipe away
PACE = 2.75                    # words a second, measured on finished voices
ARRIVES = {"pepper": 10}
NAMES = {"krispin": "Krispin", "nana_peel": "Nana Peel", "dent": "Dent", "margo": "Margo", "skye": "Skye", "tally": "Tally",
         "watts": "Watts", "button": "Button", "pepper": "Pepper"}
# natural size in a two-shot: width as a fraction of the frame, and where the middle of the body sits
SIZE = {"krispin": (.50, .645), "nana_peel": (.48, .70), "dent": (.34, .66), "margo": (.36, .66), "skye": (.37, .67), "tally": (.35, .635),
        "watts": (.42, .67), "button": (.42, .69), "pepper": (.50, .675)}
SOLO = {"krispin": .62, "nana_peel": .72, "dent": .44, "margo": .46, "skye": .50, "tally": .44, "watts": .56, "button": .54, "pepper": .66}


def read_people():
    out, cur = {}, None
    for l in open(os.path.join(ROOT, "people.txt")):
        l = l.strip()
        if l.startswith("== "):
            cur = out.setdefault(l[3:], {"nerves": [], "react": [], "diary": []})
        elif l and l[0] != "#":
            k, v = l.split(": ", 1)
            if k in ("nerves", "react", "diary"):
                cur[k].append(v)
            else:
                cur[k] = v
    return out


def read_day(day):
    head, shots, on = None, [], False
    for l in open(os.path.join(ROOT, "season1.txt")):
        l = l.rstrip("\n")
        if l.startswith("== "):
            d, kind, title, hook, ask = [x.strip() for x in l[3:].split("|")]
            on = int(d) == day
            if on:
                head = {"kind": kind, "title": title, "hook": hook, "ask": ask}
        elif on and l.strip() and not l.startswith("#"):
            m = re.match(r"(~?)(!?)\[(\w+) (\w+)\]\s*(.*)$", l)
            if m:
                shots.append({"alt": bool(m[1]), "cold": bool(m[2]), "room": m[3], "cam": m[4], "who": m[5].split(), "lines": []})
            elif l.startswith("@"):
                shots.append({"slot": l[1:].strip(), "alt": False, "cold": False})
            else:
                who, text = l.split(": ", 1)
                shots[-1]["lines"].append((who, text))
    return head, shots


def read_scenes():
    """Spare scenes, as (key, room, cam, who, lines, tag). Tags: + kept for the last days, * a postcard from someone already voted out. The key is what state.json remembers, so none is ever repeated."""
    out = []
    for block in open(os.path.join(ROOT, "scenes.txt")).read().split("\n\n"):
        rows = [l for l in block.splitlines() if l and l[0] != "#"]
        if rows:
            m = re.match(r"([+*]?)\[(\w+) (\w+)\]\s*(.*)$", rows[0])
            lines = [tuple(l.split(": ", 1)) for l in rows[1:]]
            out.append((hashlib.md5(lines[0][1].encode()).hexdigest()[:8], m[2], m[3], m[4].split(), lines, m[1]))
    return out


def seconds(shots):
    """How long this will run, near enough: speech, the breath after each line, the cut between shots, title and end card."""
    say = [l["text"] for s in shots for l in s.get("lines", [])]
    return sum(max(.7, len(re.sub(r"\([^)]*\)", "", t).split()) / PACE) for t in say) + .18 * len(say) + .4 * len(shots) + 3.2


def place(who):
    if len(who) == 1:
        return [[who[0], .5, SIZE[who[0]][1], SOLO[who[0]]]]
    if len(who) == 2:
        a, b = (SIZE[w][0] for w in who)
        gap = max(0, .96 - a - b) / 3
        return [[who[0], round(.02 + gap + a / 2, 3), SIZE[who[0]][1], a], [who[1], round(.98 - gap - b / 2, 3), SIZE[who[1]][1], b]]
    k = .74
    return [[w, x, SIZE[w][1] + (.03 if i == 1 else 0), round(SIZE[w][0] * k, 3)] for i, (w, x) in enumerate(zip(who, (.2, .5, .8)))]


def main():
    day, state, outp = int(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
    json.dump(build(day, state), open(outp, "w"), indent=1)


def build(day, state):
    if day == 1:
        return json.load(open(os.path.join(ROOT, "ep001.json")))
    head, shots = read_day(day)
    people, rng = read_people(), random.Random(1000 + day)
    today = next((o for o in state["out"] if o["day"] == day), None)
    gone_before = {o["who"] for o in state["out"] if o["day"] < day}
    here = [w for w in ALL if ARRIVES.get(w, 1) <= day and w not in gone_before]
    left = [w for w in here if not today or w != today["who"]]
    bins = sum(1 for o in state["out"] if o["day"] < day)
    out, ran = [], False

    def shot(room, cam, who, lines, **kw):
        out.append({"room": room, "cam": cam, "cast": place(who), "lines": [{"who": w, "text": t} for w, t in lines], **kw})

    for s in shots:
        if "slot" not in s:
            need = {w for w in s["who"]}
            ok = need <= set(here)
            if s["alt"] and ran:
                continue
            if ok:
                shot(s["room"], s["cam"], s["who"], s["lines"])
                if s["cold"]:
                    out.append({"sting": True})
            ran = ok
            continue
        k = s["slot"]
        ran = True
        if k == "nerves":
            # whoever goes tonight always gets a line first, so the exit lands
            others = [w for w in left]
            rng.shuffle(others)
            pair = ([today["who"]] if today else []) + others
            for w, room in zip(pair[:2], ("bedroom", "diary")):
                shot(room, "push" if room == "bedroom" else "still", [w], [(w, people[w]["nerves"][bins % 2])])
        elif k == "result":
            w, n = today["who"], NAMES[today["who"]]
            if today["how"] == "votes":
                pct = round(100 * today["votes"] / max(1, today["total"]))
                say = f"The votes are in. With {pct} percent, the lorry takes {n}."
            elif today["how"] == "tie":
                say = f"You could not agree. So I flipped a bottle cap. The lorry takes {n}."
            else:
                say = f"Not enough of you voted. So the bin decided. The lorry takes {n}."
            shot("lounge", "shake", ([w] + [x for x in left if x != w])[:3], [("lid", say)])
            shot("diary", "still", [w], [(w, people[w]["exit"])], tail=.5)
            shot("street", "creep", [], [("lid", people[w]["fact"])], where_now=n)
        elif k == "react":
            pick = sorted(left, key=lambda w: (w not in ("nana_peel", "krispin", "margo", "dent"), rng.random()))
            w = pick[bins % len(pick)]
            shot("garden", "push", [w], [(w, people[w]["react"][bins % 2])])
        elif k == "last3" or k.endswith("@last3"):
            pass
        elif k == "lastwords":
            for i, w in enumerate(left[:3]):
                shot(("lounge", "garden", "diary")[i], "push", [w], [(w, people[w]["last"])])
                if i == 0:
                    out.append({"sting": True})
        elif k == "winner":
            w, n = state["winner"], NAMES[state["winner"]]
            rest = [x for x in left if x != w]
            shot("lounge", "shake", left[:3], [("lid", f"You chose who stays. {n}. The other two, step into the light.")])
            out.append({"sting": True})
        elif k == "finale":
            if "button" in here:
                shot("lounge", "push", ["button"], [("button", "I can hear his shoes. Those are his shoes!")])
                shot("street", "creep", [], [("lid", "The lid opens. A hand reaches in. It is shaking.")])
                shot("diary", "still", ["button"], [("button", "You came back. I told them. I told all of them you'd come back.")], tail=.8)
                o = [x for x in left if x != "button"][:2]
                if o:
                    shot("garden", "shake", o, [(o[0], "Go on, little man! Go on! (laughs) Don't look back!")])
                shot("street", "creep", [], [("lid", "Bear, one. Rescued. In eleven years, that is the first thing anyone has ever come back for.")], tail=.8)
            else:
                shot("street", "creep", [], [("lid", "The lid opens. A hand reaches in. It searches. It searches again.")])
                w = "tally" if "tally" in here else left[0]
                shot("lounge", "still", [w], [(w, "He came back for him.")], tail=1.4)
                shot("street", "still", [], [("lid", "You voted for that. Good night.")], tail=1.2)
    out = [s for s in out if s.get("sting") or s["lines"]]
    if not any(s.get("sting") for s in out):                 # both openings lost their people: the sting still follows shot one
        out.insert(1, {"sting": True})
    # fill up to length with spare scenes and private moments, never the same one twice in a season
    used, uses = set(state.get("used", [])), []
    seen = [c[0] for s in out for c in s.get("cast", [])]
    spare = [x for x in read_scenes() if x[0] not in used and
             (set(x[3]) <= gone_before if x[5] == "*" else set(x[3]) <= set(left) and (not x[5] or day >= 16))]
    spare += [(f"{w}{i}", "diary", "still", [w], [(w, t)], "") for w in left for i, t in enumerate(people[w]["diary"]) if f"{w}{i}" not in used]
    rng.shuffle(spare)
    first = next(i for i, s in enumerate(out) if s.get("sting")) + 1
    last = next((i for i, s in enumerate(out) if any(l["who"] == "lid" for l in s.get("lines", [])) and i >= first), len(out))      # before the Lid's news
    at = min(first + 1, last)
    while spare and seconds(out) < AIM - 4:
        cards = sum(u[5] == "*" for u in uses)
        # one postcard a day at most (two near the end), then two people talking beats one, then faces that have not been on yet
        def rank(x):
            card = x[5] == "*"
            return (card and cards >= (2 if day >= 18 else 1), not card and cards == 0 and len(uses) == 1 and any(y[5] == "*" for y in spare),
                    day >= 16 and not x[5], not x[3] and any(not u[3] for u in uses), len(x[3]) == 1, sum(seen.count(w) for w in x[3]) / max(1, len(x[3])))
        best = min(spare, key=rank)
        spare.remove(best); uses.append(best); seen += best[3]
        out.insert(at, {"room": best[1], "cam": best[2], "cast": place(best[3]), "lines": [{"who": w, "text": t, **({"as": "POSTCARD FROM " + NAMES[w].upper()} if best[5] == "*" else {})} for w, t in best[4]]})
        last += 1; at = at + 2 if at + 2 <= last else at + 1
    uses = [u[0] for u in uses]
    n = 0
    for s in out:
        for l in s.get("lines", []):
            n += 1
            l["id"] = f"l{n:02d}"
            if l["who"] == "watts" and (s["cam"] in ("shake", "crash") or "spark" in l["text"]):
                l["fx"] = "sparks"
    ep = {"id": f"ep{day:03d}", "day": day, "kind": head["kind"], "title": head["title"], "shots": out, "in": left, "uses": uses, "hook": head["hook"]}
    ep["end_card"] = [head["ask"], "COMMENT", "ONE NAME"] if head["kind"] == "vote" else [head["ask"], "COMMENT BELOW"]
    return ep


if __name__ == "__main__":
    main()
