"""Turn the season script plus the votes so far into one night's episode file, and list everything that has to be recorded.

usage: python pipeline/build_episode.py DAY STATE.json OUT.json
       python pipeline/build_episode.py takes        writes season/all_lines.json and season/takes/season1.json (every recording of nights 2 to 20)
STATE: {"out": [{"who": "dent", "day": 3, "votes": 41, "total": 90, "how": "votes"}], "used": [...], "winner": "button"}
Night 1 is hand-placed in season/ep001.json. season1.txt says what happens, scenes.txt and people.txt hold the words.
A line keeps one id for the whole season, so one set of recordings serves every way the votes can go.
"""
import json, os, random, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "season")
ALL = ["krispin", "nana_peel", "dent", "margo", "skye", "tally", "watts", "button", "pepper"]
ARRIVES = {"pepper": 10}
AIM = {"vote": (69, 82), "bin": (69, 80), "finale": (66, 86), "short": (32, 52)}       # seconds: fill up to the first, trim down to the second
PACE = 2.75                    # words a second
NAMES = {"krispin": "Krispin", "nana_peel": "Nana Peel", "dent": "Dent", "margo": "Margo", "skye": "Skye", "tally": "Tally",
         "watts": "Watts", "button": "Button", "pepper": "Pepper"}
NUMBER = {"nana_peel": 1, "dent": 2, "margo": 3, "skye": 4, "tally": 5, "watts": 6, "krispin": 7, "button": 8, "pepper": 9}       # as introduced on night 1
# natural size in a two-shot: width as a fraction of the frame, and where the middle of the body sits
SIZE = {"krispin": (.50, .645), "nana_peel": (.48, .70), "dent": (.34, .66), "margo": (.36, .66), "skye": (.37, .67), "tally": (.35, .635),
        "watts": (.42, .67), "button": (.42, .69), "pepper": (.50, .675)}
SOLO = {"krispin": .62, "nana_peel": .72, "dent": .44, "margo": .46, "skye": .50, "tally": .44, "watts": .56, "button": .54, "pepper": .66}
# which of a housemate's lines are recorded together, about 25 seconds each
TAKES = {"a": ("nerves", "after", "lie", "gossip", "hug"), "b": ("diary", "hurt", "nice", "confess", "shock"), "c": ("react", "last", "win", "lose", "found", "promise", "memory"), "m": ("morning",)}
MOOD = {"nerves": "scared", "after": "sad", "react": "angry", "hurt": "angry", "confess": "sad", "shock": "scared", "win": "happy", "lose": "scared", "last": "scared", "found": "happy", "hug": "happy", "memory": "sad"}
TORCH = {"ninth": [[0, .30, .55], [1.0, .55, .80], [2.4, .50, .84], [9, .54, .83]],
         "all": [[0, .40, .16], [1.0, .60, .30], [2.0, .32, .46], [3.0, .66, .60], [4.4, .52, .82], [9, .54, .83]]}


def rows(name):
    return [l.rstrip("\n") for l in open(os.path.join(ROOT, name), encoding="utf-8") if l.strip() and not l.startswith("# ")]


def line(lid, who, rest, take):
    say, style = [x.strip() for x in rest.split(" | ")]
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", say)).strip()
    return {"id": lid, "who": who, "text": text, "say": say, "style": style, "take": take}


def read_people():
    """{who: {key: [line, ...]}}, with "exit" as one list of six."""
    out, cur, who, leaving = {}, None, None, False
    for l in rows("people.txt"):
        if l.startswith("== "):
            who, leaving = l[3:].strip(), False
            cur = out.setdefault(who, {})
        elif l == "[exit]":
            leaving = True
        else:
            key, rest = l.split(": ", 1)
            if leaving:
                cur.setdefault("exit", []).append(line(f"{who}-exit-{len(cur.get('exit', [])) + 1}", key, rest, f"{who}-x"))
            else:
                take = next(t for t, keys in TAKES.items() if key in keys)
                cur.setdefault(key, []).append(line(f"{who}-{key}-{len(cur.get(key, [])) + 1}", who, rest, f"{who}-{take}" if take != "m" else f"morning-{(ALL.index(who)) // 2}"))
    return out


def read_scenes():
    """{name: {"room", "cam", "opts", "cast": [(who, mood)], "lines": [...], "needs": {who}}}"""
    out, take, cur = {}, None, None
    for l in rows("scenes.txt"):
        if l.startswith("## "):
            take = l[3:].strip()
        elif l.startswith("= "):
            name, how, cast = [x.strip() for x in (l[2:] + " ").split("|")]
            room, cam, *opts = how.split()
            opts = dict(o.split("=", 1) if "=" in o else (o, True) for o in opts)
            cur = out[name] = {"name": name, "room": room, "cam": cam, "opts": opts, "cast": [tuple((c + "@").split("@")[:2]) for c in cast.split()], "lines": []}
        else:
            who, rest = l.split(": ", 1)
            cur["lines"].append(line(f"{name.replace('.', '-')}-{len(cur['lines']) + 1}", who, rest, take))
    for s in out.values():
        s["needs"] = {w for w, _ in s["cast"] if w != "in"} | {l["who"] for l in s["lines"]} - {"lid"}
        if s["name"].startswith("n11."):
            s["needs"] |= {"pepper"}
    return out


def read_day(day):
    head, steps, on = None, [], False
    for l in rows("season1.txt"):
        if l.startswith("== "):
            d, kind, title, hook, card = [x.strip() for x in l[3:].split("|")]
            on = int(d) == day
            if on:
                head = {"kind": kind, "title": title, "hook": hook, "card": [x.strip() for x in card.split("/")]}
        elif on:
            steps.append(l.strip())
    return head, steps


def kind_of(day):
    return "vote" if day == 1 else read_day(day)[0]["kind"]


def every_line():
    """Every line of nights 2 to 20, whatever the votes do."""
    return [l for s in read_scenes().values() for l in s["lines"]] + sorted([l for p in read_people().values() for ls in p.values() for l in ls], key=lambda l: l["take"].startswith("morning"))      # written last, so recorded last


def seconds(shots):
    """How long this will run, near enough: speech, sounds, the breath after each line, the cut between shots, posters, title and end card."""
    ls = [l for s in shots for l in s.get("lines", [])]
    talk = sum(max(.7, len(l["text"].split()) / PACE) + .45 * l["say"].count("<") for l in ls)
    return talk + .18 * len(ls) + .4 * len(shots) + sum(.62 * bool(s.get("freeze")) + s.get("tail", 0) + 1.7 * bool(s.get("lands")) for s in shots) + 3.2


def place(cast):
    """cast: [(who, mood)] -> positions on screen."""
    who = [w for w, _ in cast]
    mood = lambda m: [{"mood": m}] if m else []
    if len(who) == 1:
        return [[who[0], .5, SIZE[who[0]][1], SOLO[who[0]], *mood(cast[0][1])]]
    if len(who) == 2:
        a, b = (SIZE[w][0] for w in who)
        gap = max(0, .96 - a - b) / 3
        return [[who[0], round(.02 + gap + a / 2, 3), SIZE[who[0]][1], a, *mood(cast[0][1])], [who[1], round(.98 - gap - b / 2, 3), SIZE[who[1]][1], b, *mood(cast[1][1])]]
    return [[w, x, round(SIZE[w][1] + (.045 if i == 1 else -.02), 3), round(SIZE[w][0] * (.84 if i == 1 else .66), 3), *mood(m)] for i, ((w, m), x) in enumerate(zip(cast, (.2, .5, .8)))]


WHAT = {"krispin": "Crisp packet. Panics a lot.", "nana_peel": "Banana skin. Everybody's nan.", "dent": "Drinks can. Wants a fight.", "margo": "Jam jar. Better than you.",
        "skye": "Coffee cup. Thinks she's famous.", "tally": "Receipt. Remembers everything.", "watts": "Battery. Might explode.", "button": "Teddy bear. Knows something.",
        "pepper": "Pizza box. Louder than you."}


class Night:
    def __init__(self, day, state):
        self.day, self.state = day, state
        self.head, self.steps = read_day(day)
        self.people, self.scenes, self.rng = read_people(), read_scenes(), random.Random(1000 + day)
        self.today = next((o for o in state["out"] if o["day"] == day), None)
        gone = {o["who"] for o in state["out"] if o["day"] < day}
        self.here = [w for w in ALL if ARRIVES.get(w, 1) <= day and w not in gone]
        self.left = [w for w in self.here if not self.today or w != self.today["who"]]
        self.gone, self.used, self.uses = gone, set(state.get("used", [])), []
        self.now, self.shots, self.seen, self.crossed = self.here, [], [], None
        odd = [[x.strip() for x in r.split("|")] for r in rows("unclear.txt")]           # jokes that need explaining: left out, or cut down to the clear part
        self.trim = {r[0]: r[1] for r in odd if len(r) > 1}
        self.silent = tuple(rows("unrecorded.txt")) + tuple(r[0] for r in odd if len(r) == 1)      # and lines nobody has voiced yet
        self.trailer, self.fill_at, self.fill_now = False, None, []                    # where spare scenes go, and who was in the house at that point

    # ---- small helpers
    def add(self, room, cam, cast, lines, **kw):
        self.shots.append({"room": room, "cam": cam, "cast": place(cast), "lines": [dict(l) for l in lines], **kw})
        self.seen += [w for w, _ in cast]
        return self.shots[-1]

    def order(self, who):
        """Whoever has been on screen least tonight goes first; ties are drawn by lot."""
        who = list(who); self.rng.shuffle(who)
        return sorted(who, key=self.seen.count)

    def can(self, name):
        return self.scenes[name]["needs"] <= set(self.now) and name not in self.uses

    def says(self, who, key):
        """That person's next line of a kind, never one they have already said this season."""
        ls = self.people[who].get(key, [])
        return next((l for l in ls if not l["id"].startswith(self.silent or ("-",)) and l["id"] not in self.used and l["id"] not in self.uses), None)

    def play(self, name, **kw):
        s, o = self.scenes[name], self.scenes[name]["opts"]
        cast = [c for c in s["cast"] if c[0] != "in"]
        if any(c[0] == "in" for c in s["cast"]):
            cast = [(w, "") for w in self.order(self.now)[:3]]
        lines = [dict(l) for l in s["lines"]]
        extra = {k: True for k in ("crowd", "lorry", "gary", "freeze") if o.get(k)}
        if o.get("dark"):
            extra["light"] = "dark"
        if o.get("wall"):
            extra.update(wall=o["wall"], torch=TORCH[o["torch"]], lead=.25)
        if o.get("board"):
            faces = self.order(self.now)
            if o["board"] == "out" and self.today:                # the red frame stops on whoever is going
                faces = [w for w in faces if w != self.today["who"]] + [self.today["who"]]
            extra.update(board=faces, board_says={"in": ["WHO GETS BINNED?", "YOU DECIDE"], "out": ["VOTE CLOSED", "NO GOING BACK"], "keep": ["WHO STAYS?", "SAVE ONE"]}[o["board"]])
        if o.get("tail"):
            extra["tail"] = float(o["tail"])
        if o.get("lands"):
            l = next(l for l in lines if l["who"] == o["lands"])
            l.update(lands=[o["lands"]], pause=1.6, card=[NAMES[o["lands"]].upper(), "Pizza box. Behind the sofa."])
            if o.get("creak"):
                l.update(creak=True, pause=2.2)
            extra["cam"] = "wide"
        elif o.get("creak"):
            lines[0].update(creak=True, pause=1.2)
        self.uses.append(name)
        cam = extra.pop("cam", s["cam"])
        self.add(s["room"], cam, cast, lines, **{**extra, **kw})

    # ---- the things a script line can ask for
    def step(self, l):
        if l == "sting":
            self.shots.append({"sting": True}); return
        if l == "@fill":
            self.fill_at = len(self.shots); self.fill_now = list(self.now); return
        if l.startswith("@"):
            what, *args = l[1:].split()
            return getattr(self, "do_" + what)(*args)
        if l.startswith("! "):
            return self.play(l[2:])
        m = re.match(r"\+(\d?)\s+(.*)", l)
        names = [x.strip() for x in (m[2] if m else l).split("/")]
        for n in [n for n in names if self.can(n)][:int(m[1] or 2) if m else 1]:
            self.play(n)

    def do_say(self, key, n, room, cam):
        n, who = int(n), [w for w in self.order(self.now) if self.says(w, key)]
        if key == "nerves" and self.today and self.today["who"] in who:       # whoever goes tonight always gets a line first, so the exit lands
            who.remove(self.today["who"]); who.insert(0, self.today["who"])
        for w in who[:n]:
            x = self.says(w, key)
            self.uses.append(x["id"])
            self.add(room, cam, [(w, MOOD.get(key, ""))], [x])

    def do_result(self):
        o = self.today
        w, ex = o["who"], self.people[o["who"]]["exit"]
        self.play(f"res.{o['how']}" if o["how"] != "votes" else ("res.votes", "res.votes2", "res.votes3")[(self.day // 3) % 3])
        share = f"{round(100 * o['votes'] / max(1, o['total']))}% of your votes" if o["how"] == "votes" else "Unlucky."
        self.add("lounge", "crash", [(w, "scared")], [{**ex[0], "card": [NAMES[w].upper(), share], "no": NUMBER[w]}], freeze=True, lead=.05, tail=.05)
        self.add("lounge", "shake", [(w, "scared")], ex[1:3])
        self.add("garden", "crash", [(w, "scared")], [ex[3]])
        gary = {} if w == "watts" else {"gary": w}                             # a battery must never go in the lorry
        self.add("street", "crash", [], [ex[4]], lorry=True, **gary)
        self.add("street", "push", [], [ex[5]])
        self.now = self.left

    def do_roast(self):
        for w in self.order([x for x in self.now if x != "pepper"])[:5]:
            self.play(f"n11.{w}")
            self.shots[-1]["lines"].append(dict(self.people[w]["hurt"][0]))

    def do_twist(self):
        """The one who crossed the name out: always somebody who was there on night 7, and never the same story twice."""
        who = [w for w in self.order(self.now) if w != "pepper"]
        k = self.crossed = who[0]
        rest = self.order([w for w in self.now if w != k])
        self.shots.append({"room": "lounge", "cam": "crash", "cast": place([(k, "scared")]), "lines": [], "mystery": [NAMES[k].upper(), "KNEW ALL ALONG", k], "no": NUMBER[k], "tail": 1.0})
        self.add("lounge", "shake", [(rest[0], "scared")], self.people[rest[0]]["shock"])
        self.play("n13.why")
        self.add("diary", "push", [(k, "sad")], self.people[k]["confess"])
        self.add("garden", "shake", [(rest[1], "scared")], self.people[rest[1]]["shock"])

    def do_posters(self):
        who = self.order(self.now)[:1] + sorted(self.gone, key=ALL.index)
        l = self.scenes["n16.poster"]["lines"]
        self.uses.append("n16.poster")
        for i, w in enumerate(who[:4]):
            self.shots.append({"room": "lounge", "cam": "still", "cast": place([(w, "")]), "lines": [dict(l[0], no=NUMBER[w])] if i == 0 else [], "no": NUMBER[w],
                               "mystery": [NAMES[w].upper(), "MISSING. PLEASE HELP ME FIND THEM", w], "lead": .1, "tail": .1 if i == 0 else .55})

    def do_winner(self):
        w = self.state["winner"]
        l = dict(self.scenes["n20.you"]["lines"][0], card=[NAMES[w].upper(), "SAVED BY YOU"], no=NUMBER[w])
        self.uses.append("n20.you")
        self.add("lounge", "crash", [(w, "happy")], [l], freeze=True, lead=.05, tail=.05)
        self.add("lounge", "shake", [(w, "happy")], self.people[w]["win"])
        for x in [x for x in self.now if x != w]:
            self.add("lounge", "shake", [(x, "scared")], self.people[x]["lose"])

    def do_found(self):
        w = self.state["winner"]
        self.add("lounge", "crash", [(w, "happy")], self.people[w]["found"])

    def do_hug(self):
        w = self.state["winner"]
        self.add("garden", "push", [(w, "happy")], self.people[w]["hug"], tail=.3)

    def do_promise(self):
        w = self.state["winner"]
        self.add("lounge", "push", [(w, "calm")], self.people[w]["promise"], tail=.3)

    def do_next(self):
        self.trailer = True                                       # added last, once it is settled what tonight has used up

    def next_time(self):
        """Two loud lines from tomorrow's real episode, by people who are still here. Tomorrow never depends on a vote that is not counted yet."""
        soon = Night(self.day + 1, {**self.state, "used": [*self.used, *self.uses]}).build(trailer=False)
        pick = []
        for s in soon["shots"][1:]:
            for l in s.get("lines", []):
                if (l["who"] in self.left or self.day == 13) and l["who"] not in ("lid", *[p[1]["who"] for p in pick]) and s["cast"] and not s.get("lands") \
                        and 1 < len(l["text"].split()) <= 12 and l["text"][-1] in "!?" and "confess" not in l["id"]:
                    pick.append((s, l))
        loud = sorted(pick, key=lambda p: -sum(w.isupper() and len(w) > 1 for w in re.findall(r"[A-Za-z']+", p[1]["text"])))[:2]
        for s, l in loud:
            mood = next((c[4]["mood"] for c in s["cast"] if c[0] == l["who"] and len(c) > 4), "")
            self.add(s["room"], "shake", [(l["who"], mood)], [{k: v for k, v in l.items() if k in ("id", "who", "text", "say", "style", "take")}],
                     next=True, lead=.12, tail=.05, **({"light": "dark"} if s.get("light") else {}))

    def fill(self):
        """Spare scenes until the night is long enough: people who have hardly been on, two at a time, then private moments."""
        low, high = AIM[self.head["kind"]]
        at, who = self.fill_at, set(self.fill_now)
        spare = [s for n, s in self.scenes.items() if n.startswith("any.") and s["needs"] <= who and n not in self.used and n not in self.silent]
        while at is not None and seconds(self.shots) < low:
            keep, self.shots = self.shots, []
            if spare:
                self.rng.shuffle(spare)
                s = min(spare, key=lambda s: sum(self.seen.count(w) for w in s["needs"]))
                spare.remove(s)
                self.play(s["name"])
            else:
                self.now = list(who)
                self.do_say("diary", 1, "diary", "push")
                if not self.shots:
                    self.do_say("gossip", 1, "diary", "push")
            new, self.shots = self.shots, keep
            if not new:
                break
            self.shots[at:at] = new
            at += len(new)

    def introduce(self):
        """Every video is somebody's first: the first time a housemate says something, a card says who and what they are."""
        met = {x["card"][0] for s in self.shots for l in s.get("lines", []) if (x := l).get("card")}
        for s in self.shots[1:]:                                                      # the first shot already has the hook written on it
            if s.get("wall") or s.get("next") or s.get("freeze") or s.get("board") or s.get("gary") or s.get("lorry") or s.get("exit"):
                continue
            here = {c[0] for c in s.get("cast", [])}
            for l in s.get("lines", []):
                w = l["who"]
                if w in here and w in WHAT and NAMES[w].upper() not in met and len(l["text"].split()) >= 4:
                    l["card"] = [NAMES[w].upper(), WHAT[w]]; met.add(NAMES[w].upper())

    def build(self, trailer=True):
        maybe = []
        for l in self.steps:
            n = len(self.shots)
            self.step(l[2:] if l.startswith("? ") else l)
            if l.startswith("? "):
                maybe += self.shots[n:]
        low, high = AIM[self.head["kind"]]
        for s in reversed(maybe):
            if seconds(self.shots) > high:
                self.shots = [x for x in self.shots if x is not s]
                self.uses = [u for u in self.uses if u not in [l['id'] for l in s['lines']]]
        self.fill()
        if self.trailer and trailer:
            self.next_time()
        for s in self.shots:
            for l in s.get("lines", []):
                if l["who"] == "watts" and s["cam"] in ("shake", "crash"):
                    l["fx"] = "sparks"
                if l["who"] == "lid" and s.get("light") == "dark" and "LIGHTS" in l["text"]:
                    l.update(fx="lights", pause=.8)
                if l["id"] in self.trim:
                    l.update(src=l["id"], full=l["text"], text=self.trim[l["id"]])
        self.introduce()
        ep = {"id": f"ep{self.day:03d}", "day": self.day, "kind": self.head["kind"], "title": self.head["title"], "hook": self.head["hook"], "end_card": self.head["card"],
              "short": self.head["kind"] == "short", "in": self.left, "uses": self.uses, "shots": self.shots}
        ep["gone"] = [o["who"] for o in self.state["out"] if o["day"] < self.day]        # their photos go up on the lounge wall, one more after every eviction
        if ep["kind"] in ("vote", "short") and self.day != 14:                     # whenever the last question is about a housemate
            ep["end_faces"] = [w for w in ALL if w in self.left] + ep["gone"]
        if self.crossed:
            ep["crossed"] = self.crossed
        return ep


def build(day, state):
    if day == 1:
        ep = json.load(open(os.path.join(ROOT, "ep001.json"), encoding="utf-8"))
        return {"kind": "vote", "in": [w for w in ALL if w not in ARRIVES], "uses": [], **ep}
    return Night(day, state).build()


def write_takes():
    """season/all_lines.json: every line, in recording order, in the shape gemini_voice.py cuts by. season/takes/season1.json: the same, for Google's own page."""
    import gemini_voice as G
    groups = {}
    for l in every_line():
        groups.setdefault(l["take"], []).append(l)
    everything = {"id": "season1", "shots": [{"take": t, "lines": ls} for t, ls in groups.items()]}
    json.dump(everything, open(os.path.join(ROOT, "all_lines.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(G.takes(everything), open(os.path.join(ROOT, "takes", "season1.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for t, ls in groups.items():
        n, who = sum(len(l["text"].split()) for l in ls), sorted({l["who"] for l in ls})
        print(f"{t:12} {len(ls):2} lines {n:4} words, about {n / PACE + .45 * sum(l['say'].count('<') for l in ls) + .3 * len(ls):3.0f} s  {' + '.join(who)}")
    print(len(groups), "recordings,", sum(map(len, groups.values())), "lines")


if __name__ == "__main__":
    if sys.argv[1] == "takes":
        write_takes()
    else:
        json.dump(build(int(sys.argv[1]), json.load(open(sys.argv[2]))), open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
