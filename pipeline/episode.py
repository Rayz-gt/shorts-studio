"""Render a whole Bin Night episode: rooms, puppets with jiggling googly eyes, lip sync, cuts, captions, sound.

usage: python pipeline/episode.py season/ep001.json VOICE_DIR OUT.mp4 [--stills t1,t2,...] [--workers 4]
VOICE_DIR holds <line id>.wav (finished voices). Optional next to them: <line id>.words.json (word timings).
Rhubarb Lip Sync is found through $RHUBARB or PATH.
"""
import hashlib, json, math, multiprocessing as mp, os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import acts
import bincam_overlay as B
import composite as C
import gary
import moves
import show
import sound as S
from paint import over, to_bgra
from wall import Wall, torch

W, H, FPS, SR = 1080, 1920, 30, 48000
CAST = json.load(open(os.path.join(HERE, "..", "cast", "cast.json")))
ROOM = {"lounge": "LOUNGE CAM", "bedroom": "BEDROOM CAM", "diary": "BIN DIARY", "garden": "GARDEN CAM", "street": "STREET CAM", "wall": "WALL CAM", "binstreet": "STREET CAM", "home": ""}
GAP, STING_S = 0.16, 1.15
cv2.setNumThreads(1)


# ---------- small helpers ----------
def wobble(t, seed, freqs=(0.31, 0.53, 0.97), amps=(1.0, 0.5, 0.25)):
    return sum(a * math.sin(2 * math.pi * f * t + seed * (k + 1.7)) for k, (f, a) in enumerate(zip(freqs, amps)))


def ease(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def load_wav(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def loudness(y):
    """Smoothed 0..1 loudness per video frame: opens fast, closes slower, like a jaw."""
    hop = SR // FPS
    n = len(y) // hop + 1
    rms = np.array([np.sqrt(np.mean(y[i * hop:(i + 1) * hop] ** 2) + 1e-10) if i * hop < len(y) else 0 for i in range(n)])
    lv = np.clip((rms / (np.percentile(rms, 95) + 1e-9) - 0.12) / 0.88, 0, 1)
    out, cur = np.zeros(n), 0.0
    for i, v in enumerate(lv):
        cur += (v - cur) * (0.65 if v > cur else 0.35)
        out[i] = cur
    return out


def rhubarb(wav, text):
    exe = os.getenv("RHUBARB") or shutil.which("rhubarb")
    with tempfile.TemporaryDirectory() as d:
        w, t = os.path.join(d, "a.wav"), os.path.join(d, "a.txt")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", wav, "-ac", "1", "-ar", "16000", w], check=True)
        open(t, "w").write(spoken(text))
        r = subprocess.run([exe, "-q", "-f", "json", "--extendedShapes", "GHX", "--threads", "1", "-d", t, w], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["mouthCues"]


def spoken(text):
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", text)).strip()


def caption_groups(text, dur, y, words=None):
    """Two to four words at a time. Uses real word timings when present, else shares the voiced time out by length."""
    toks = spoken(text).split()
    if words and len(words) == len(toks):
        spans = [(w[0], w[1]) for w in words]
    else:
        lv = loudness(y)
        on = np.where(lv > 0.06)[0]
        a, b = (on[0] / FPS, on[-1] / FPS + 0.05) if len(on) else (0, dur)
        size = np.array([len(re.sub(r"\W", "", t)) + 1.6 + (2.2 if re.search(r"[.?!]$", t) else 1.0 if t.endswith(",") else 0) for t in toks])
        edge = a + (b - a) * np.concatenate([[0], np.cumsum(size) / size.sum()])
        spans = list(zip(edge[:-1], edge[1:]))
    groups, cur = [], []
    for i, t in enumerate(toks):
        cur.append(i)
        chars = sum(len(toks[k]) + 1 for k in cur)
        wide = i + 1 < len(toks) and B.font(B.BLACK, 92).getlength(" ".join(toks[k] for k in cur + [i + 1]).upper()) > W - 170      # one row at a time, never a word left over
        if re.search(r"[.?!]$", t) or len(cur) >= 4 or chars >= 17 or wide or i == len(toks) - 1:
            groups.append(cur); cur = []
    return [{"words": [toks[k] for k in g], "t": [spans[k][0] for k in g], "start": spans[g[0]][0],
             "end": (spans[groups[gi + 1][0]][0] if gi + 1 < len(groups) else dur)} for gi, g in enumerate(groups)]


# ---------- puppets ----------
# mood: brow tilt (+ is angry, - is worried), how far the lids rest shut, how high the brows sit
MOODS = {"calm": (0, .0, 0), "angry": (.42, .16, -.7), "scared": (-.45, 0, 1.0), "sad": (-.42, .20, .2), "smug": (.10, .36, .2), "happy": (-.12, 0, .7),
         "posh": (.05, .42, .9)}
NATURE = {"krispin": "calm", "nana_peel": "happy", "dent": "angry", "margo": "posh", "skye": "happy", "tally": "smug", "watts": "scared", "button": "sad", "pepper": "smug"}


class Puppet:
    """One cut-out at working size, with cached mouth sprites and code-drawn googly eyes."""
    PW = 760

    def __init__(self, name):
        self.name, self.c = name, CAST[name]
        im = Image.open(self.c["img"]).convert("RGBA")
        self.k = self.PW / im.width
        self.base = to_bgra(im.resize((self.PW, round(im.height * self.k)), Image.LANCZOS))
        b = self.base[..., :3].astype(np.float32)               # a touch darker at the foot, so it sits in the room
        b *= np.linspace(1.04, 0.72, b.shape[0])[:, None, None] ** 1.0
        self.base[..., :3] = np.clip(b + self.rim(self.base[..., 3]), 0, 255).astype(np.uint8)
        self.h, self.w = self.base.shape[:2]
        self.mouths = {}
        self.eyes = [self.eye(max(8, int(e[2] * self.w))) for e in self.c["eyes"]]
        self.lids = [self.lid_colour(e) for e in self.c["eyes"]]

    @staticmethod
    def rim(alpha):
        """Light that catches the edges: a warm lamp from the upper left, a cool one behind on the right."""
        a = cv2.GaussianBlur(alpha.astype(np.float32) / 255, (0, 0), 7)
        inside = alpha.astype(np.float32) / 255
        def edge(dx, dy):
            return cv2.GaussianBlur(np.clip(a - cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1]), 0, 1) * inside, (0, 0), 3)[..., None]
        return edge(16, 14) * np.float32([55, 100, 140]) + edge(-15, 4) * np.float32([120, 82, 38])

    def lid_colour(self, e):
        r = max(6, int(e[2] * self.w)); cx, cy = int(e[0] * self.w), int(e[1] * self.h)
        ring = self.base[max(0, cy - int(r * 1.7)):max(1, cy - int(r * 1.15)), max(0, cx - r):cx + r].reshape(-1, 4)
        ring = ring[ring[:, 3] > 200]
        return np.median(ring[:, :3], 0) * .82 if len(ring) else np.float32([60, 60, 60])

    def face(self, im, closed, mood, lift):
        """Eyelids and eyebrows, drawn over the googly eyes. This is where the acting happens."""
        tilt, half, up = MOODS[mood]
        n = len(self.c["eyes"])
        for k, e in enumerate(self.c["eyes"]):
            r, cx, cy = max(8, int(e[2] * self.w)), int(e[0] * self.w), int(e[1] * self.h)
            c = max(closed, half)
            if c > .02:
                R = r + 3
                y0, x0 = max(0, cy - R), max(0, cx - R)
                roi = im[y0:cy + R, x0:cx + R]
                gy, gx = np.mgrid[y0:y0 + roi.shape[0], x0:x0 + roi.shape[1]].astype(np.float32)
                gx, gy = gx - cx, gy - cy
                side = 0 if n == 1 else (1 if k == 0 else -1)              # +1 where the nose is to the right
                line = -R + 2 * R * c + (gx * side) * tilt * .9 * (closed < .5) + (1 - (gx / R) ** 2) * R * .22 * c
                disc = np.clip(R - np.sqrt(gx * gx + gy * gy) + .5, 0, 1)
                q = (disc * np.clip(line - gy + .5, 0, 1))[..., None]
                shade = self.lids[k] * (1.12 - .25 * np.clip((gy + R) / (2 * R), 0, 1))[..., None]
                crease = np.clip(1 - np.abs(line - gy) / max(2, r * .09), 0, 1)[..., None] * disc[..., None]
                roi[..., :3] = (roi[..., :3] * (1 - q) + shade * q) * (1 - .75 * crease)
            if n == 1 and self.name == "button" and k:
                continue
            L, by = r * .95, cy - r * (1.42 + .30 * (up + lift))
            side = 1 if (e[0] < sum(x[0] for x in self.c["eyes"]) / n or n == 1) else -1
            dy = tilt * L * .75 * side
            a, b, mid = (cx - L, by - dy), (cx + L, by + dy), (cx, by - r * .20)
            pts = np.int32([[(1 - u) ** 2 * a[0] + 2 * u * (1 - u) * mid[0] + u * u * b[0], (1 - u) ** 2 * a[1] + 2 * u * (1 - u) * mid[1] + u * u * b[1]]
                            for u in np.linspace(0, 1, 12)])
            cv2.polylines(im, [pts], False, (18, 16, 20, 255), max(6, int(r * .34)), cv2.LINE_AA)

    def eye(self, r):
        s, R = 4, r * 4
        im = Image.new("RGBA", (2 * R + 16 * s, 2 * R + 16 * s), (0, 0, 0, 0))
        d, c = ImageDraw.Draw(im), R + 8 * s
        d.ellipse([c - R - 3 * s, c - R - s, c + R + 3 * s, c + R + 6 * s], fill=(0, 0, 0, 95))
        d.ellipse([c - R, c - R, c + R, c + R], fill=(188, 192, 190, 255))
        d.ellipse([c - R * .93, c - R * .93, c + R * .93, c + R * .93], fill=(232, 235, 232, 255))
        d.ellipse([c - R * .86, c - R * .88, c + R * .86, c + R * .80], fill=(250, 251, 248, 255))
        white = im.resize((im.width // s, im.height // s), Image.LANCZOS)
        P = int(R * .56)
        pm = Image.new("RGBA", (2 * P + 2 * s, 2 * P + 2 * s), (0, 0, 0, 0))
        d = ImageDraw.Draw(pm)
        d.ellipse([s, s, 2 * P + s, 2 * P + s], fill=(12, 12, 14, 255))
        d.ellipse([P * .45, P * .35, P * .95, P * .80], fill=(235, 240, 240, 215))
        pupil = pm.resize((pm.width // s, pm.height // s), Image.LANCZOS)
        glare = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(glare).chord([c - R * .78, c - R * .82, c + R * .78, c + R * .5], 200, 340, fill=(255, 255, 255, 60))
        glare = glare.resize(white.size, Image.LANCZOS)
        return to_bgra(white), to_bgra(pupil), to_bgra(glare), r

    def mouth(self, shape, rest):
        key = (shape, rest if shape == "X" else "")
        if key not in self.mouths:
            mw = int(self.c["mouth"][2] * self.w)
            im = Image.new("RGBA", (mw * 4, mw * 4), (0, 0, 0, 0))
            C.viseme_mouth(ImageDraw.Draw(im), im.width / 2, im.height / 2, mw * 2, shape, rest)
            self.mouths[key] = to_bgra(im.resize((mw * 2, mw * 2), Image.LANCZOS))
        return self.mouths[key]

    def draw(self, shape, rest, pupils, m, closed=0.0, mood="calm", lift=0.0, eyes_only=False):
        im = np.zeros_like(self.base) if eyes_only else self.base.copy()
        for (ex, ey, _), (white, pupil, glare, r), (px, py) in zip(self.c["eyes"], self.eyes, pupils):
            cx, cy = int(ex * self.w), int(ey * self.h)
            over(im, white, cx - white.shape[1] // 2, cy - white.shape[0] // 2)
            over(im, pupil, int(cx + px * r * .40 - pupil.shape[1] / 2), int(cy + py * r * .40 - pupil.shape[0] / 2))
            over(im, glare, cx - glare.shape[1] // 2, cy - glare.shape[0] // 2)
        self.face(im, closed, mood, lift)
        s = self.mouth(shape, rest)
        if shape not in "XA":
            f = 0.86 + 0.34 * m
            s = cv2.resize(s, (s.shape[1], max(8, int(s.shape[0] * f))), interpolation=cv2.INTER_LINEAR)
        mx, my, _ = self.c["mouth"]
        over(im, s, int(mx * self.w - s.shape[1] / 2), int(my * self.h - s.shape[0] / 2))
        return im


class Jiggle:
    """A loose pupil on a spring: falls, swings and rattles when the body moves."""
    def __init__(self, seed):
        self.p, self.v, self.r = np.zeros(2), np.zeros(2), random.Random(seed)

    def step(self, target, kick):
        a = 95 * (np.array(target) - self.p) - 7.5 * self.v + np.array(kick) * 160
        self.v += a / FPS
        self.p += self.v / FPS
        n = np.linalg.norm(self.p)
        if n > 1:                                            # bounce off the rim
            u = self.p / n
            self.p = u
            self.v -= 1.5 * max(0, self.v @ u) * u
        return tuple(self.p)


# ---------- plan ----------
WHIP_S = .24                                                              # a camera change rolls in over seven frames
CARD_S = 2.0                                                              # a long end card is where people swipe away
HOOK_S = 3.6                                                              # the big promise over the opening shot
FALL_S = .30                                                              # how long a housemate is in the air


def light_level(s, t):
    """1 = lights on. A dark shot sits near black until its lights stutter on."""
    if s["slam"] is not None and 0 <= t - s["slam"] < .55:
        a = t - s["slam"]
        return .32 if a < .10 or .18 < a < .30 or .38 < a < .43 else .9
    if s["light"] != "dark":
        return 1.0
    if s["lit"] is None or t < s["lit"]:
        return .30
    a = t - s["lit"]
    return 1.0 if a > .42 or .13 <= a < .20 else .9 if a < .05 else .30


def headlights(frame, s, t, cx, cy, z):
    """The lorry pulls up: its beams swell and sweep over everything, and the picture shakes with the engine."""
    a = (t - s["start"]) / max(.1, s["end"] - s["start"])
    yy, xx = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
    k = .25 + .75 * ease(a * 1.3)
    g = np.zeros_like(xx)
    mx, my = W * (.5 + (.231 - .5 - (cx - .5) * .72) * 1.06 * z), H * (.5 + (.55 - .5 - (cy - .5) * .72) * 1.06 * z)      # where the lorry is on screen
    for side in (-1, 1):
        x0, y0 = mx + side * W * .034 * z, my + 6 * math.sin(t * 40)
        d2 = ((xx - x0) / (30 + 62 * k)) ** 2 + ((yy - y0) / (30 + 62 * k)) ** 2
        g += k * np.exp(-d2) + .30 * k * np.exp(-np.abs(yy - y0) / (14 + 10 * k)) * np.exp(-np.abs(xx - x0) / 520)
    g = cv2.resize(np.minimum(g, 1.5), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    red = .5 + .5 * math.sin(t * 9)
    return np.clip(frame * (1 - .25 * k) + g * np.float32([205, 232, 255]) + k * red * np.float32([0, 6, 26]), 0, 255).astype(np.uint8)


def drop(land, t):
    """Height above the floor (frame heights), squash, and dust age for someone thrown in at `land`."""
    if land is None or t >= land + 1.1:
        return 0.0, 0.0, None
    a = t - land
    if a < 0:
        k = max(0.0, min(1.0, (a + FALL_S) / FALL_S))
        return 1.05 * (1 - k * k), -.20 * k, None
    hop = .050 * max(0, math.sin(math.pi * a / .26)) if a < .26 else .014 * max(0, math.sin(math.pi * (a - .26) / .16)) if a < .42 else 0
    return hop, .36 * math.exp(-a * 8) * math.cos(a * 24), a


def open_up(cues, lv):
    """Rhubarb sometimes hears a shout as one long "mmm" and keeps the mouth shut. Nobody shouts with a shut mouth: after a moment it opens."""
    out = []
    for c in cues:
        loud = lv[int(c["start"] * FPS):max(int(c["start"] * FPS) + 1, int(c["end"] * FPS))]
        if c["value"] in "AX" and c["end"] - c["start"] > .20 and len(loud) and float(np.mean(loud)) > .35:
            a, b = c["start"] + .06, c["end"] - .05
            out += [{**c, "end": a}, {"start": a, "end": (a + b) / 2, "value": "D"}, {"start": (a + b) / 2, "end": b, "value": "C"}, {"start": b, "end": c["end"], "value": "B"}]
        else:
            out.append(c)
    return out


def lipsync(ep, vdir):
    """Mouth cues for every line, four at a time, cached next to the voice files."""
    def one(l):
        wav = os.path.join(vdir, l["id"] + ".wav")
        cached, stamp = wav + ".cues.json", hashlib.md5(open(wav, "rb").read()).hexdigest()
        c = json.load(open(cached)) if os.path.exists(cached) else {}
        if c.get("stamp") != stamp:
            json.dump({"stamp": stamp, "cues": rhubarb(wav, l["text"])}, open(cached, "w"))
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        list(ex.map(one, [l for sh in ep["shots"] for l in sh.get("lines", [])]))


FLASH_IN, BACK_S = .30, 1.10


def last_card(ep, t, dur, said, shots, cues):
    shots.append({"kind": "card", "start": t, "end": t + dur, "text": ep["end_card"], "lines": said}); cues.append(("slam", t + .05))
    if ep.get("end_faces"):                                               # the box jumps from face to face and never settles: that part is up to them
        cues += [("tick", t + a) for a in card_hops(dur)]
    return t + dur


def plan(ep, vdir):
    """Put every line on the clock. Returns shots with absolute times, plus the sound cues."""
    lipsync(ep, vdir)
    t, shots, cues = 0.0, [], []
    for si, sh in enumerate(ep["shots"]):
        if sh.get("sting") or sh.get("ask"):                              # "ask": the last screen, with the host asking its question out loud
            said, b = [], t + (.04 if sh.get("sting") else .12)
            for l in sh.get("lines", []):                                 # the host can shout the show's name over the title
                wav = os.path.join(vdir, l["id"] + ".wav"); y = load_wav(wav)
                said.append({**l, "start": b, "end": b + len(y) / SR, "wav": wav, "lv": loudness(y), "caps": caption_groups(l["text"], len(y) / SR, y)})
                b = said[-1]["end"] + .12
            if sh.get("ask"):
                t = last_card(ep, t, max(CARD_S, b + .55 - t), said, shots, cues); continue
            shots.append({"kind": "sting", "start": t, "end": max(t + STING_S, b if said else 0), "lines": said, "big": bool(said)})
            cues += [("slam", t + 0.18)] + [("crowd", t + .1)] * bool(said); t = shots[-1]["end"]
            continue
        if sh.get("eight"):                                               # the show's own title turns out to be wrong
            shots.append({"kind": "eight", "start": t, "end": t + EIGHT_S, "text": sh["eight"], "lines": []})
            cues += [("tape", t), ("scratch", t + WRONG - .30), ("hit", t + WRONG + .02), ("zap", t + WRONG)]; t += EIGHT_S
            continue
        if sh.get("words"):                                               # one plain sentence on the show's own green, for turning the page
            said, b = [], t + .12
            for l in sh.get("lines", []):
                wav = os.path.join(vdir, l["id"] + ".wav"); y = load_wav(wav)
                said.append({**l, "start": b, "end": b + len(y) / SR, "wav": wav, "lv": loudness(y), "caps": caption_groups(l["text"], len(y) / SR, y)}); b = said[-1]["end"] + .12
            shots.append({"kind": "words", "start": t, "end": max(t + sh.get("for", 1.5), b), "text": sh["words"], "lines": said})
            cues += [("tape", t), ("slam", t + .05)]; t = shots[-1]["end"]
            continue
        if sh.get("back"):                                                # the tape runs backwards to where it all began
            shots.append({"kind": "back", "start": t, "end": t + BACK_S, "text": sh["back"], "lines": []}); cues += [("rewind", t), ("tape", t)]; t += BACK_S
            continue
        s = {"kind": "scene", "start": t, "say": sh.get("say"), "day": sh.get("day"), "say_y": sh.get("say_y"), "room": sh["room"], "cam": sh.get("cam", "push"), "cast": sh["cast"], "lines": [],
             "seed": si, "light": sh.get("light", "on"), "lit": None, "slam": None, "lands": {}, "whip": sh.get("whip", bool(shots) and shots[-1]["kind"] == "scene" and (shots[-1]["room"], bool(shots[-1]["board"])) != (sh["room"], bool(sh.get("board"))) and not sh.get("next")),
             "wall": sh.get("wall"), "torch": sh.get("torch"), "lorry": sh.get("lorry"), "creaks": [],
             "board": sh.get("board"), "board_says": sh.get("board_says"), "cap_y": sh.get("cap_y", .04 if sh.get("wall") in ("all", "two") else .215), "thrown": sh.get("thrown"), "memory": sh.get("memory"), "stay": sh.get("stay") or sh.get("memory"), "no": sh.get("no", "?"), "gary": None, "next": sh.get("next"), "snap": t if sh.get("mystery") else None, "poster": sh.get("mystery")}
        if sh.get("wall"):
            cues += [("scratch", t)] if si == 0 else [("torch", t)]
        if sh.get("flash"):                                               # no build-up: he is already opening his mouth, and somebody is already screaming
            e = t - FLASH_IN
            s["gary"] = {"named": t - 9, "eat": e, "food": sh["flash"], "meet": None, "stands": False, "spits": None, "secret": True, "crumbs": [(70, 200, 90), (225, 232, 236), (40, 60, 220), (90, 190, 235)]}
            cues += [("scream", t), ("growl", t), ("slurp", e + gary.INHALE - .05), ("clang", e + gary.BITE), ("crunch", e + gary.BITE), ("crunch", e + gary.BITE + .33), ("crunch", e + gary.BITE + .66)]
            s["end"] = t = e + gary.BITE + 1.35                        # long enough to see him chew
            shots.append(s)
            continue
        if sh.get("lorry"):
            cues += [("lorry", t)]
        if sh.get("thrown"):
            cues += [("fall", t + acts.IN - .30), ("thud", t + acts.IN), ("shuffle", t + acts.IN + .08), ("clang", t + acts.IN + .02), ("pop", t + acts.IN + acts.PEEK)]
        if sh.get("memory"):
            cues += [("dream", t)]
        if sh.get("slam"):                                                # the lid shuts on them: a bang, and the lights nearly go
            s["slam"] = t + .12
            cues += [("slam", t + .12), ("clang", t + .12)]
        t += sh.get("lead", 0.10 if si == 0 else 0.22)
        for li, l in enumerate(sh.get("lines", [])):
            t += l.get("pause", 0)
            if l.get("fed"):                                              # said once Gary has bitten
                s["gary"]["eat"] = t
                t += gary.BITE + .25
            wav = os.path.join(vdir, l["id"] + ".wav")
            y = load_wav(wav)
            wj = os.path.join(vdir, l["id"] + ".words.json")
            words = json.load(open(wj)) if os.path.exists(wj) else None
            dur = len(y) / SR
            c = json.load(open(wav + ".cues.json"))
            s["lines"].append({**l, "start": t, "end": t + dur, "cues": open_up(c["cues"], loudness(y)), "lv": loudness(y),
                               "caps": [] if l.get("no_caps") else caption_groups(l["text"], dur, y, words), "wav": wav})      # "no_caps": the picture already says it in big letters
            if sh.get("gary") and s["gary"] is None and l["who"] in ("lid", sh["gary"]):     # he opens his eyes on his name
                s["gary"] = {"named": t + .1 if l["who"] == "lid" else s["start"] + .12, "eat": None, "food": sh["gary"] if sh["gary"] in CAST else None,
                             "meet": sh.get("meet"), "stands": l["who"] == sh["gary"], "spits": sh.get("spits"), "secret": sh.get("secret"), "label": sh.get("label"),
                             "crumbs": [(214, 150, 70), (176, 112, 44), (240, 242, 244), (236, 178, 110)] if sh["gary"] == "sofa" else None}
            for who in l.get("lands", []):                                # thrown in from above, just before this line
                s["lands"][who] = t - .55
                cues += [("fall", t - .55 - FALL_S), ("thud", t - .55)]
                if l.get("creak"):                                        # the lid opens first, and everyone looks up
                    s["creaks"].append(t - .55 - FALL_S - 1.15)
                    cues += [("creak", t - .55 - FALL_S - 1.15)]
            if l.get("card"):
                cues.append(("pop", t - .02))
            if l.get("hit") and words:                                    # a stab of brass exactly on one word
                cues.append(("hit", t + words[l["hit"]][0]))
            act = l.get("act") or acts.usual(l, sh, shots + [s])            # everyone has a habit, so you know them by the second time
            if act:
                s["lines"][-1]["act"] = act
                cues += acts.sounds(act, t, dur)
            if l.get("fx") == "lights":                                   # somebody finds the light
                s["lit"] = t - .75
                cues += [("click", t - .75), ("click", t - .62), ("click", t - .42)]
            if l.get("fx") == "sparks":
                cues += [("zap", t + 0.1), ("zap", t + dur * 0.6)]
            t += dur + l.get("gap", GAP)
        for l in s["lines"]:                                              # who is that? Only said when the picture doesn't show it, and once for the host
            if l["who"] == "lid":
                l["tag"] = "" if any(x["who"] == "lid" for q in shots for x in q.get("lines", [])) or l is not next(x for x in s["lines"] if x["who"] == "lid") else "THE LID, YOUR HOST"
                if not l["tag"] and s["cast"] and not s["board"]:                 # never let it look as if somebody in the room said it
                    l["tag"] = "THE LID"
            else:
                l["tag"] = "" if l["who"] in [c[0] for c in sh["cast"]] or sh.get("gary") == l["who"] else CAST[l["who"]]["label"]
            if l.get("as"):
                l["tag"] = l["as"]
        if sh.get("freeze"):                                              # the picture freezes into a poster of whoever just spoke
            s["snap"], s["poster"] = t, s["lines"][-1].pop("card")
            t += show.POSTER_S
        if si == 0 or s["room"] in ("diary", "wall"):                      # a camera starts recording
            cues.append(("bleep", s["start"] + .06))
        if s["snap"] is not None:
            cues += [("shutter", s["snap"]), ("hit", s["snap"])]
        t += sh.get("tail", 0.18)
        if sh.get("gary"):
            g = s["gary"]
            if g["stands"]:                                               # the loser is already in the road, and has just had the last word
                g["eat"] = t - gary.INHALE + .2
            elif g["food"] and g["eat"] is None:
                g["eat"] = t
            t = max(t, g["eat"] + sh.get("eats_for", gary.EAT_S)) if g["eat"] is not None else t
            cues += [("horn", g["named"]), ("clang", g["named"] + .02), ("growl", g["named"] + .35)]
            if g["spits"] and g["eat"] is not None:
                cues += [("flop", g["eat"] + gary.SPIT), ("thud", g["eat"] + gary.SPIT + .30)]
            if g["eat"] is not None:
                e = g["eat"]
                cues += [("scream", e + gary.INHALE - .1)] if g["stands"] else [("fall", e + gary.LAND - FALL_S), ("thud", e + gary.LAND), ("scream", e + .42)]
                cues += [("slurp", e + gary.INHALE - .05),
                         ("clang", e + gary.BITE), ("crunch", e + gary.BITE), ("crunch", e + gary.BITE + .33), ("crunch", e + gary.BITE + .66), ("burp", e + gary.BURP)]
        if sh.get("board"):
            cues += [("tick", a) for a in show.hops(s["start"], t)]
        if sh.get("next") and not ep["shots"][si - 1].get("next"):
            cues.append(("rewind", s["start"]))
        if sh.get("crowd"):
            cues.append(("crowd", s["start"]))
        s["end"] = t
        s["moves"] = moves.block(s, next((x for x in reversed(shots) if x["kind"] == "scene"), None))
        cues += moves.sounds(s["moves"])
        if s["whip"]:
            cues.append(("tape", s["start"]))
        cues.append(("whoosh", s["start"]) if si and not s["whip"] and not ep["shots"][si - 1].get("sting") else ("none", 0))
        if s["cam"] == "crash" and s["lines"]:
            cues.append(("boom", s["lines"][0]["start"]))
        shots.append(s)
    if ep.get("end_card") and (not shots or shots[-1]["kind"] != "card"):
        t = last_card(ep, t, CARD_S, [], shots, cues)
    return shots, cues, t


# ---------- finish (the approved Bin Cam look) ----------
class Finish:
    def __init__(self, day):
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        nx, ny = (x - W / 2) / (W / 2), (y - H / 2) / (H / 2)
        f = (1 + 0.10 * (nx * nx + ny * ny)) / 1.2
        self.m1, self.m2 = cv2.convertMaps((nx * f * W / 2 + W / 2).astype(np.float32), (ny * f * H / 2 + H / 2).astype(np.float32), cv2.CV_16SC2)
        v = 1 - 0.50 * ((nx ** 2 + ny ** 2) / 2)
        v[::4] *= 0.965
        self.v = cv2.merge([(v * 255).astype(np.uint8)] * 3)
        rng = np.random.default_rng(3)
        self.noise = []
        for _ in range(6):
            n = cv2.resize(rng.normal(0, 6, (H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
            self.noise.append(cv2.merge([np.clip(n + 128, 0, 255).astype(np.uint8)] * 3))
        k = 0.72                                                 # how much of the real colour survives the night-vision tint
        lum = np.array([.1, .6, .3]) * 1.25                      # from BGR
        self.mat = np.array([[.45 * (1 - k) * c for c in lum], [(1 - k) * c for c in lum], [.55 * (1 - k) * c for c in lum]], np.float32)
        self.mat += np.eye(3, dtype=np.float32) * k
        self.mat = np.hstack([self.mat, np.array([[-22 * .45 * (1 - k)], [-22 * (1 - k)], [-22 * .55 * (1 - k)]], np.float32)])
        self.day, self.chrome = day, {}
        x = np.arange(256) / 255
        self.curve = np.clip(255 * (.45 * x + .55 * (3 * x ** 2 - 2 * x ** 3)) * (1.22 - .22 * x), 0, 255).astype(np.uint8)       # lift the faces, keep the blacks

    def __call__(self, frame, i, cam):
        a = cv2.remap(frame, self.m1, self.m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.transform(a, self.mat)
        s = cv2.resize(a, (W // 6, H // 6), interpolation=cv2.INTER_AREA)          # bloom: bright things glow
        s = cv2.GaussianBlur(cv2.subtract(s, (168, 168, 168, 0)), (0, 0), 9)
        a = cv2.add(a, cv2.resize(cv2.convertScaleAbs(s, alpha=.9), (W, H)))
        a = cv2.LUT(a, self.curve)
        a = cv2.addWeighted(a, 1, self.noise[i % 6], 1, -128)
        a = cv2.multiply(a, self.v, scale=1 / 255)
        ch = self.layer(cam)
        over(a, ch[:270], 0, 0)                                  # the chrome only lives in the top and bottom strips
        over(a, ch[H - 140:], 0, H - 140)
        if cam and (i // 15) % 2 == 0:
            cv2.circle(a, (86, 154), 16, (42, 42, 255), -1, cv2.LINE_AA)
        return a

    def layer(self, cam):
        if cam not in self.chrome:
            base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d, mono = ImageDraw.Draw(base), B.font(B.MONO, 40)     # nothing in the middle: the faces, the name card and the captions own that
            if cam:
                B.outlined(d, (118, 132), cam, mono, "white", "black", 3)
                B.outlined(d, (W - 296, 132), f"DAY {self.day}", mono, "white", "black", 3, anchor="ra")
            for (x0, y0, dx, dy) in [(40, 102, 1, 1), (W - 40, 102, -1, 1), (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)]:
                d.line([(x0, y0), (x0 + 64 * dx, y0)], fill=(255, 255, 255, 190), width=4)
                d.line([(x0, y0), (x0, y0 + 64 * dy)], fill=(255, 255, 255, 190), width=4)
            self.chrome[cam] = to_bgra(base)
        return self.chrome[cam]


# ---------- captions ----------
_caps = {}


def caption_img(words, active, speaker, colour, hot="#FFE44D"):
    key = (tuple(words), active, speaker, hot)
    if key in _caps:
        return _caps[key]
    f, txt = B.font(B.BLACK, 92), [w.upper() for w in words]
    space = f.getlength(" ")
    lines, cur, x = [], [], 0
    for i, w in enumerate(txt):
        L = f.getlength(w)
        if cur and x + L > W - 170:
            lines.append((cur, x - space)); cur, x = [], 0
        cur.append((i, w, x)); x += L + space
    lines.append((cur, x - space))
    im = Image.new("RGBA", (W, 90 + 112 * len(lines) + 30), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if speaker:
        B.outlined(d, (W / 2, 40), speaker, B.font(B.BLACK, 48), colour, "black", 7, anchor="mm")
    for li, (ws, tot) in enumerate(lines):
        for i, w, x in ws:
            B.outlined(d, ((W - tot) / 2 + x, 84 + 112 * li), w, f, hot if i == active else "white", "black", 11, anchor="lt")
    _caps[key] = to_bgra(im)
    return _caps[key]


# ---------- drawing one shot ----------
def closeup(c):
    """Zoom and centre that put one puppet big in frame, with its head just under the captions."""
    _, x, y, w = c
    img = CAST[c[0]]["img"]
    if img not in _ratio:
        a = Image.open(img).size
        _ratio[img] = a[1] / a[0]
    ph = w * W * _ratio[img]                                              # height in the wide shot
    z = min(.86 / w, 1010 / ph, 2.0)
    z = max(z, 1.12)
    top = y * H - ph / 2
    cy = (top - (.415 * H - H / 2) / z) / H
    lim = .5 * (1 - 1 / z) + .06                                          # never look past the edge of the room
    return min(max(x, .5 - lim), .5 + lim), min(max(cy, .5 - lim), .5 + lim), z


_ratio = {}


def camera(s, t, focus):
    """Return centre x, y (in frame units) and zoom. Reality-show editing: wide, then punch in on whoever is talking."""
    n = len(s["cast"])
    dur = s["end"] - s["start"]
    if s["cam"] == "face":                                                # nose against the glass, from the first frame
        c = next((c for c in s["cast"] if c[0] == s["lines"][focus["i"] or 0]["who"]), s["cast"][0])
        a = t - s["start"]; x, y, z = closeup(c); z *= 1.18 if n == 1 else 1; j = .004
        return x + j * math.sin(a * 23) + j * math.sin(a * 37), y + j * math.cos(a * 29), z * (1.0 + .16 * ease(a / max(dur, .1)) + .22 * math.exp(-a * 11)), 0
    p = (t - s["start"]) / max(dur, .1)
    if not n:
        if s["cam"] == "crash":                                           # push towards the lorry at the end of the street
            return .34 - .05 * p, .5 + .03 * p + .0016 * math.sin(t * 70), 1.26 + .70 * p, 0
        return .5, .5, 1.0 + .10 * p, 0
    wide = (.5, .5, 1.0 + .05 * p)
    li = focus["i"]
    if li is None:
        return *wide, 0
    l = s["lines"][li]
    coming = next((x for x in s["lands"].values() if x - FALL_S - .25 <= t < x + .40), None)
    if coming is not None and n > 1:                                      # someone is about to drop in: wide shot, and it hits the camera too
        a = t - coming
        k = .018 * math.exp(-a * 9) * math.sin(a * 60) if a > 0 else 0
        return .5, .5 + k, 1.03, .5 if 0 <= a < .06 else 0
    if s["slam"] is not None and t < s["slam"] + .3:
        a = max(0.0, t - s["slam"])
        return .5, .5 + .024 * math.exp(-a * 8) * math.sin(a * 55), 1.05, .5 * (0 < a < .06)
    if s["cam"] == "wide":
        return .5, .5, 1.0 + .07 * p, 0
    u = (t - l["start"]) / max(l["end"] - l["start"], .1)
    who = next((c for c in s["cast"] if c[0] == l["who"]), None)
    if who is None:                                                       # The Lid speaks: everyone looks up, camera tilts up
        return .5, .5 - .045 * ease(u * 3) + .06 * bool(l.get("card")), 1.04 + .03 * u, 0
    who = (who[0], moves.where(s["moves"], who[0], who[1], t)[0], *who[2:4])
    close = closeup(who)
    close = (close[0], close[1], close[2] * (1 + .05 * u))
    if l.get("card"):                                                     # leave room for the name card under the face
        k = max(1.0, close[2] * .80)
        close = (.5 + (close[0] - .5) * (k - 1) / max(.01, close[2] - 1), close[1] + .055, k)
    if n == 1:
        z0 = 1.02
        if s["cam"] == "crash":
            k = ease((t - l["start"] - .35) / .22)
            return .5 + (close[0] - .5) * k, .5 + (close[1] - .5) * k, z0 + (close[2] * 1.08 - z0) * k, .8 * (0 < k < 1)
        if s["cam"] == "still":
            return .5, .5 + .03 * u, z0 + .16 * u, 0
        return .5, .5 + .05 * bool(l.get("card")), z0 + .10 * u, 0
    if l.get("look") == "you":
        return .5, .5 + .01 * u, 1.0 + .10 * ease(u * 1.2), 0
    if li == 0 and s["cam"] != "crash":
        return *wide, 0
    if s["cam"] == "creep":
        k = u
        return .5 + (close[0] - .5) * k, .5 + (close[1] - .5) * k, 1 + (close[2] - 1) * k, 0
    if li == 0:                                                           # crash zoom into the first line
        k = ease((t - l["start"] - .5) / .2)
        return .5 + (close[0] - .5) * k, .5 + (close[1] - .5) * k, 1.0 + (close[2] - 1) * k, .8 * (0 < k < 1)
    return *close, 0


def render_shot(args):
    ep, s, si, out, stills = args
    random.seed(si)
    fin = Finish(s.get("day") or ep["day"])
    f0, f1 = round(s["start"] * FPS), round(s["end"] * FPS)
    enc = None
    if stills is None:
        enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                                "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-maxrate", "7M", "-bufsize", "10M", "-g", "60", "-pix_fmt", "yuv420p", "-threads", "2", out],
                               stdin=subprocess.PIPE)

    def emit(img, i):
        age = i / FPS - s["start"]
        if s.get("whip") and age < WHIP_S:                                # the camera feed switches: one clean roll of the tape
            img = whip(img, i, max(0, age) / WHIP_S)
        if stills is None:
            enc.stdin.write(img.tobytes())
        elif i in stills:
            cv2.imwrite(f"{out}_{i / FPS:05.1f}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    if s["kind"] != "scene":
        draw = {"sting": sting, "back": back, "eight": eight, "words": words}.get(s["kind"], card)
        for i in range(f0, f1):
            if stills is None or i in stills:
                emit(draw(ep, s, i / FPS - s["start"], fin, i), i)
    else:
        scene(ep, s, fin, f0, f1, emit, stills)
    if enc:
        enc.stdin.close(); enc.wait()
    return out


def scene(ep, s, fin, f0, f1, emit, stills):
    if s["board"]:
        return board(s, fin, f0, f1, emit, stills)
    wall = Wall(s["wall"], W, H) if s["wall"] else None
    path = os.path.join(HERE, "..", "cast", "rooms", f"room_{'lounge' if wall else s['room']}.jpg")
    plate = C.cover(Image.open(path).convert("RGB")).resize((int(W * 1.16), int(H * 1.16)), Image.LANCZOS)
    plate = cv2.cvtColor(np.asarray(plate), cv2.COLOR_RGB2BGR)
    if s["room"] == "lounge" and not wall:
        acts.photos(plate, [Puppet(n).draw("X", "flat", [(0, .1)] * len(CAST[n]["eyes"]), 0) for n in ep.get("gone", [])])
    small = cv2.resize(plate, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.2), (plate.shape[1], plate.shape[0]), interpolation=cv2.INTER_CUBIC)
    if s["thrown"]:
        return thrown_in(ep, s, plate, fin, range(f0, f1), emit, stills)
    if s["gary"]:
        return meet_gary(ep, s, soft, fin, range(f0, f1), emit, stills)
    glow = np.zeros((H // 4, W // 4), np.float32)
    cv2.ellipse(glow, (W // 8, 0), (W // 7, H // 14), 0, 0, 360, 1.0, -1)
    glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 26), (W, H))
    glow = cv2.merge([glow * 30, glow * 120, glow * 235])
    extra = [c[4] if len(c) > 4 else {} for c in s["cast"]]
    s = {**s, "cast": [c[:4] for c in s["cast"]]}
    pups = [Puppet(c[0]) for c in s["cast"]]
    beam, motes = haze(s["room"]), Motes(s["seed"])
    jig = [[Jiggle(si * 7 + k) for k, _ in enumerate(p.eyes)] for si, p in enumerate(pups)]
    carded = any(l.get("card") for l in s["lines"])                       # a name card is coming, so no stickers as well
    prev_bob, near = [0.0] * len(pups), [0.0] * len(pups)
    crowd = len(pups) > 2                                                 # enough people for a front row and a back row
    back = [max(0.0, min(1.0, (.68 - c[2]) / .10)) if crowd else 0.0 for c in s["cast"]]
    tags = []
    for c, p in zip(s["cast"], pups):
        im = Image.new("RGBA", (620, 150), (0, 0, 0, 0))
        B.sticker(im, p.c["label"], 310, 75, 44, -4 if c[1] < .5 else 5)
        tags.append(to_bgra(im))
    rng = random.Random(s["seed"])
    for i in range(f0, f1):
        t = i / FPS
        li = next((k for k, l in enumerate(s["lines"]) if l["start"] <= t < l["end"] + GAP), None)
        if li is None and s["lines"]:
            li = next((k for k, l in enumerate(s["lines"]) if l["start"] > t), len(s["lines"]) - 1)      # between lines, look at whoever is about to talk
        line = s["lines"][li] if li is not None else None
        lt = t - line["start"] if line else 0
        talking = line is not None and 0 <= lt < line["end"] - line["start"]
        m = float(line["lv"][min(int(lt * FPS), len(line["lv"]) - 1)]) if talking else 0.0
        want = stills is None or i in stills
        if s["snap"] is not None and t >= s["snap"]:
            if want:
                key = ("poster", s["seed"])
                if key not in _caps:
                    who = s["poster"][2] if len(s["poster"]) > 2 else s["cast"][0][0]
                    face = Puppet(who)
                    _caps[key] = show.Poster(face.draw("D", "smirk", [(0, .05)] * len(face.eyes), .6, 0, "calm", .8), CAST[who]["colour"], *s["poster"][:2],
                                                  s["lines"][-1].get("no", "?") if s["lines"] else s["no"], secret=not s["cast"])
                img = _caps[key](t - s["snap"])
                captions(img, line, lt, talking)
                emit(img, i)
            continue
        cx, cy, z, blur = camera(s, t, {"i": li})
        loud = max(0, m - .72) * 3
        amp = (1.0 + 1.6 * (s["cam"] == "shake")) * (1 + 2.2 * loud)
        cx += amp * .0045 * wobble(t * .8, 1) + loud * .006 * math.sin(t * 61)
        cy += amp * .0025 * wobble(t * .9, 2) + loud * .004 * math.cos(t * 53)
        if want:                                                          # room, moving a little less than the puppets
            zb = 1 + (z - 1) * .72
            src = soft if (z > 1.22 and s["cast"]) else plate
            k = zb * W / plate.shape[1] * 1.16 / 1.16
            sc = (W * 1.06 / plate.shape[1]) * zb
            ox = W / 2 - (plate.shape[1] / 2 + (cx - .5) * .72 * plate.shape[1] / 1.16) * sc
            oy = H / 2 - (plate.shape[0] / 2 + (cy - .5) * .72 * plate.shape[0] / 1.16) * sc
            frame = cv2.warpAffine(src, np.float32([[sc, 0, ox], [0, sc, oy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            lit = light_level(s, t)
            if s["memory"]:
                pass
            elif wall:
                a = t - s["start"]
                flick = .35 if s["seed"] and (0 < a < .05 or .10 < a < .14) else 1.0
                frame = wall(*torch(s["torch"], a), flick)
                zz = 1.0 + .10 * ease(a / max(.1, s["end"] - s["start"]))
                fx, fy = .5, torch(s["torch"], 99)[1]
                frame = cv2.warpAffine(frame, np.float32([[zz, 0, fx * W * (1 - zz) + 8 * wobble(t, 3)], [0, zz, fy * H * (1 - zz) + 8 * wobble(t, 5)]]), (W, H), borderMode=cv2.BORDER_REFLECT)
            elif lit > .5:
                frame = cv2.add(frame, beam)
            else:
                frame = cv2.transform(frame, np.float32([[lit * 1.5, lit * .5, 0, 5], [0, lit * 1.3, lit * .3, 3], [0, 0, lit * 1.2, 1]]))
            if s["lorry"]:
                frame = headlights(frame, s, t, cx, cy, zb)
            ck = max([ease((t - c) / .5) * (1 - ease((t - c - 2.2) / .5)) for c in s["creaks"]] + [0])
            if ck > 0:                                                    # the lid opens: cold street light pours in
                frame = np.clip(frame * (1 - .35 * ck) + glow[..., :1] * np.float32([7.5, 6.0, 4.6]) * ck, 0, 255).astype(np.uint8)
            lid = line is not None and line["who"] == "lid" and not wall
            if lid:                                                       # the light under the lid breathes with its voice
                frame = np.clip(frame + glow * (0.15 + 0.50 * m), 0, 255).astype(np.uint8)
        heads = None
        speaker_x = next((c[1] for c in s["cast"] if line and c[0] == line["who"]), None)
        order = sorted(range(len(pups)), key=lambda k: (bool(line) and s["cast"][k][0] == line["who"], s["cast"][k][2]))     # nearer ones stand in front
        for k in order:
            p, (name, x, y, wfrac) = pups[k], s["cast"][k]
            x, tilt, lift_, give, moving = moves.where(s["moves"], name, x, t)
            land = s["lands"].get(name)
            if land is not None and t < land - FALL_S:
                continue
            high, squash, dust = drop(land, t)
            other = next((v for w, v in s["lands"].items() if w != name and v - FALL_S <= t < v + .9), None)
            me = talking and line["who"] == name
            star = bool(line) and line["who"] == name and lt > -.25 or land is not None and land - FALL_S <= t < land + .5
            near[k] += (float(star) - near[k]) * .28                      # whoever has the floor comes forward and sharp, the rest fall back
            sd = k * 2.3 + 1 + s["seed"]
            mm = m if me else 0.0
            start = max(0.0, 1 - abs(lt - .10) / .10) if (line and not me and s["cam"] in ("crash", "shake") and lt < .3) else 0
            hop = abs(math.sin(math.pi * 3.1 * t + sd)) * mm
            idle = abs(math.sin(math.pi * (.62 + .11 * (k % 4)) * t + sd)) ** 3      # everyone fidgets, each at their own speed
            bob = 26 * mm * .6 + 30 * hop + 34 * start + 4 * wobble(t * 1.4, sd + 3) + 13 * idle * (not me)
            shiver = 5 * math.sin(t * 74 + sd) if (name == "watts" and (me or s["cam"] == "shake")) else 0
            if other is not None and 0 <= t - other < .30:                # the floor jumps when someone lands
                bob += 46 * math.sin(math.pi * (t - other) / .30)
            bob += (high + lift_) * H
            kick = (.022 * wobble(t * 2.2, sd) + shiver * .02, -(bob - prev_bob[k]) * .045)
            prev_bob[k] = bob
            if moving:
                kick = (kick[0] + .05 * math.sin(t * 40 + sd), kick[1])
            if line and me and line.get("look") == "up":
                look = (.10 * wobble(t, sd), -.80)
            elif line and line.get("look") == "you":                        # straight down the lens, at the person holding the phone
                look = (0, .04)
            elif any(c <= t < c + 1.4 for c in s["creaks"]) or line and line["who"] == "lid":
                look = (.15 * wobble(t, sd), -.92)
            elif me or speaker_x is None or len(pups) == 1:
                look = (.12 * wobble(t * .9, sd), .10 + .10 * wobble(t * .7, sd + 5))
            else:
                look = (.72 * (1 if speaker_x > x else -1), .10)
            if other is not None:
                ox_ = next(c[1] for c in s["cast"] if s["lands"].get(c[0]) == other)
                look = (.7 * (1 if ox_ > x else -1), -.8 if t < other else .15)
            pp = [j.step(look, kick) for j in jig[k]]
            if not want:
                continue
            shape = "X"
            if me:
                shape = next((c["value"] for c in line["cues"] if c["start"] <= lt < c["end"]), "X")
            rest = p.c.get("rest", "smirk")
            if not me and line and (start > 0 or line.get("fx") == "sparks" or (s["cam"] == "shake" and line["who"] != name)):
                shape = "E" if start > 0 or s["cam"] == "shake" and lt < 1.0 else shape
            mood = line.get("moods", {}).get(name) or (line.get("mood") if line["who"] == name else None) if line else None
            if any(c <= t for c in s["creaks"]) and land is None:
                mood = "scared"
            mood = "scared" if other is not None or (land is not None and t < land + .35) else mood or extra[k].get("mood") or NATURE.get(name, "calm")
            if other is not None and t < other + .5:
                shape = "D"
            rest = "flat" if mood in ("scared", "sad", "angry") else rest
            closed = blink(t, k * 7 + s["seed"])
            if "wake" in extra[k]:                                        # asleep until this line, then the eyes flutter open
                w = next((l["start"] for l in s["lines"] if l["id"] == extra[k]["wake"]), s["start"]) - .1
                a = t - w
                closed = 1.0 if a < 0 else max(closed, 1 - a / .5 if a < .25 else .55 + .35 * math.sin(a * 22) if a < .6 else 0)
            lift = .8 * mm if me else 0
            img = p.draw(shape, rest, pp, mm, closed, mood, lift)
            if lit < .5:                                                  # in the dark there is only a shape and two eyes
                e = p.draw("X", rest, pp, 0, closed, mood, lift, eyes_only=True)
                img[..., :3] = (img[..., :3] * (lit * np.float32([1.5, 1.2, .9]))).astype(np.uint8)
                if closed < .8:
                    keep = e[..., 3:4] > 0
                    img = np.where(keep & (e[..., :3].max(2, keepdims=True) > 150), (e * np.float32([.92, .92, .80, 1])).astype(np.uint8), img)
            if wall:                                                      # only the torch lights him
                q = 1 - min(1, abs(torch(s["torch"], t - s["start"])[1] - y + .08) / .42)
                img[..., :3] = cv2.convertScaleAbs(img[..., :3] * np.float32([.80, 1.0, .84]), alpha=.50 + .58 * q)
            if me and line.get("act"):
                shiver += acts.shake(line["act"], lt)
            breathe = .016 * math.sin(2 * math.pi * (.36 + .05 * (k % 4)) * t + sd) + .018 * idle * (not me)
            sy = 1 + breathe + .055 * mm + .035 * start
            sx = 1 - breathe * .6 - .028 * mm + squash * .8
            sy -= squash + give
            sx += give * .7
            if me and line.get("act") == "print":                         # the receipt gets longer the more it says
                sy += .20 * ease(lt / max(.4, line["end"] - line["start"]))
            lean = 2.3 * wobble(t * (.8 + .13 * (k % 3)), sd) + 3.4 * mm * math.sin(2 * math.pi * 1.25 * t + sd) - (3.5 * start * (1 if (speaker_x or .5) > x else -1))
            base_w = W * wfrac * ((1 + .13 * near[k]) * (1 - .10 * back[k] * (1 - near[k])) if crowd else 1)
            u = base_w / p.w * z
            foot_x = (x - cx) * W * z + W / 2 + shiver * z
            foot_y = ((y * H + p.h * W * wfrac / p.w / 2 + (18 * near[k] if crowd else 0)) - cy * H) * z + H / 2
            a = math.radians(-tilt if moving else lean)
            ca, sa = math.cos(a), math.sin(a)
            M = np.float32([[ca * sx * u, sa * sy * u, 0], [-sa * sx * u, ca * sy * u, 0]])
            piv = M[:, :2] @ np.float32([p.w / 2, p.h * .97])
            M[:, 2] = [foot_x - piv[0], foot_y - bob * z - piv[1]]
            if abs(tilt) > 25:                                            # over and over: turn about the middle, resting on whatever is lowest
                mid = M[:, :2] @ np.float32([p.w / 2, p.h / 2])
                low = (abs(sa) * p.w + abs(ca) * p.h) * u / 2
                M[:, 2] = [foot_x - mid[0], foot_y - bob * z - low - mid[1]]
            sw, sh = base_w * z * .56, 40 * z                             # contact shadow stays on the floor
            x0, x1 = int(max(0, foot_x - sw * 1.5)), int(min(W, foot_x + sw * 1.5))
            y0, y1 = int(max(0, foot_y - sh * 2.6)), int(min(H, foot_y + sh * 2.6))
            if x1 > x0 and y1 > y0:
                gy, gx = np.mgrid[y0:y1:4, x0:x1:4].astype(np.float32)
                q = np.exp(-(((gx - foot_x) / sw) ** 2 + ((gy - foot_y + 8) / sh) ** 2) * 1.4) * max(.12, .80 - .004 * bob)
                q = cv2.resize(q, (x1 - x0, y1 - y0))[..., None]
                frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * (1 - q)).astype(np.uint8)
            corners = (M[:, :2] @ np.float32([[0, p.w, 0, p.w], [0, 0, p.h, p.h]])) + M[:, 2:]
            bx, by = max(0, int(corners[0].min()) - 2), max(0, int(corners[1].min()) - 2)
            ex, ey = min(W, int(corners[0].max()) + 3), min(H, int(corners[1].max()) + 3)
            if ex > bx and ey > by:
                M[:, 2] -= [bx, by]
                # premultiplied, so the edges stay clean when warped
                pm = img.copy(); al = img[..., 3:4].astype(np.uint16); pm[..., :3] = (img[..., :3] * al // 255).astype(np.uint8)
                sp = cv2.warpAffine(pm, M, (ex - bx, ey - by), flags=cv2.INTER_AREA if u < .7 else cv2.INTER_LINEAR)
                far = (1 - near[k]) * crowd * (line is not None and (speaker_x is not None or .35))      # a long lens: only the speaker is in focus
                soft_ = far * ((1.0 + 2.6 * back[k]) * z if z > 1.15 else 1.6 * back[k])
                if soft_ > .6:
                    sp = cv2.GaussianBlur(sp, (0, 0), soft_)
                dim = 1 - far * (.10 + .20 * back[k])
                if dim < .98:
                    sp[..., :3] = cv2.convertScaleAbs(sp[..., :3], alpha=dim)
                dst = frame[by:ey, bx:ex]
                dst[:] = np.clip(sp[..., :3].astype(np.uint16) + dst.astype(np.uint16) * (255 - sp[..., 3:4].astype(np.uint16)) // 255, 0, 255).astype(np.uint8)
            if me and line.get("act"):
                heads = (foot_x, foot_y - bob * z - p.h * u * sy, p.w * u)
            if dust is not None:
                puff(frame, foot_x, foot_y, base_w * z, dust, k)
            if name == "watts" and line and (line.get("fx") == "sparks" or s["cam"] == "shake") and rng.random() < .55:
                sparks(frame, foot_x, foot_y - p.h * u * .98, 90 * z, rng)
        if not want:
            continue
        if heads:
            frame = acts.draw(frame, line["act"], lt, line["end"] - line["start"], *heads, rng)
        if blur:
            kb = 31
            frame = cv2.addWeighted(cv2.blur(frame, (1, kb)), .6, cv2.blur(frame, (kb, 1)), .4, 0)
        motes(frame, t, cx, cy, z, lit * (not wall))
        if s["memory"]:
            img = acts.memory(frame, t - s["start"], s["end"] - s["start"])
            captions(img, line, lt, talking, s["cap_y"])
            emit(img, i)
            continue
        names = s["wall"] in ("all", "two")                               # the wall is written on right up to the top
        img = fin(frame, i, "" if names else ROOM[s["room"]])
        if not names:
            clock(img, i)
        for c, p, tag in zip(s["cast"], pups, tags):                      # name stickers, only while the shot is wide
            if not carded and not talking and z < 1.16 and lit > .5 and len(pups) < 5 and not s["next"] and t > s["lands"].get(c[0], -1) + .2 and all(t > b for w, _, b, *_ in s["moves"] if w == c[0]) and not (line and line.get("card")):
                fx = (c[1] - cx) * W * z + W / 2
                fy = min(H * .845, ((c[2] * H + p.h * W * c[3] / p.w / 2) - cy * H) * z + H / 2 + 46)
                over(img, tag, int(min(max(fx, 190), W - 190) - 310), int(fy - 75))
        if line and line.get("card") and lt > -.05:
            name_card(img, line, lt, line["end"] - line["start"])
        banner(ep, s, img, t, .875 if s["cam"] == "face" else None)
        if s["next"]:
            show.next_time(img, t - s["start"], ep["shots"][s["seed"] - 1].get("next"))
        if s["wall"] and not s["cast"]:
            face_cam(img, s, t)
        captions(img, line, lt, talking, s["cap_y"])
        emit(img, i)


def face_cam(img, s, t):
    """Whoever is talking about the wall, in a little window of their own: a voice with nobody on screen is hard to follow."""
    l = next((l for l in reversed(s["lines"]) if l["start"] - .08 <= t and l["who"] in CAST and l["who"] != "lid"), None)
    if l is None or any(x["start"] <= t for x in s["lines"] if x["who"] == "lid" and x["start"] > l["start"]):
        return
    y = torch(s["torch"], t - s["start"])[1]
    if y < .7:                                                            # only once the torch is down at the bottom: never over the names it is lighting
        return
    p, a, lt = _caps.get(("face", l["who"])) or Puppet(l["who"]), min(t - l["start"] + .08, (y - .7) * 2), t - l["start"]
    _caps["face", l["who"]] = p
    talk = 0 <= lt < l["end"] - l["start"]
    shape = next((c["value"] for c in l["cues"] if c["start"] <= lt < c["end"]), "X") if talk else "X"
    m = float(l["lv"][min(len(l["lv"]) - 1, int(lt * FPS))]) if talk else 0
    look = (.25 * math.sin(t * 1.7), .45)
    b = p.draw(shape, "flat", [look, look], m, 1.0 if int(t * FPS) % 83 < 4 else 0, "scared", .3 * m)
    w, h, r = 400, 400, 44
    ex = [e[:2] for e in p.c["eyes"]]; fx = sum(e[0] for e in ex) / len(ex) * p.w; fy = (sum(e[1] for e in ex) / len(ex) * .5 + p.c["mouth"][1] * .5) * p.h
    k = w * .60 / max(1.0, 2.6 * abs(ex[0][0] - ex[-1][0]) * p.w)
    M = np.float32([[k, 0, w / 2 - fx * k], [0, k, h * .52 - fy * k + 7 * math.sin(t * 9) * m]])
    pm = b.astype(np.float32); pm[..., :3] *= pm[..., 3:4] / 255
    sp = cv2.warpAffine(pm, M, (w, h), flags=cv2.INTER_AREA)
    yy = np.linspace(1, 0, h, dtype=np.float32)[:, None, None]
    win = np.float32([22, 44, 20]) * (1.1 + 1.5 * yy) * (1 - sp[..., 3:4] / 255) + sp[..., :3] * .94
    mask = np.zeros((h, w), np.uint8); cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1); cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for x, y in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (x, y), r, 255, -1, cv2.LINE_AA)
    rim = cv2.dilate(cv2.copyMakeBorder(mask, 10, 10, 10, 10, cv2.BORDER_CONSTANT), np.ones((13, 13), np.uint8))
    out = np.zeros((h + 20, w + 20, 4), np.uint8); out[..., :3] = 255; out[..., 3] = rim
    inner = out[10:-10, 10:-10].astype(np.float32); al = mask[..., None] / 255.0
    inner[..., :3] = inner[..., :3] * (1 - al) + win * al
    out[10:-10, 10:-10] = np.clip(inner, 0, 255).astype(np.uint8)
    g = min(1, a / .16); g = g * (1 + .10 * math.sin(g * math.pi))
    out = cv2.resize(out, None, fx=max(.05, g), fy=max(.05, g), interpolation=cv2.INTER_AREA)
    over(img, out, (W - out.shape[1]) // 2, int(H * .245 - out.shape[0] / 2))


def banner(ep, s, img, t, y=None):
    for say, on, off in hook_beats(ep, s):                                # what this is and why you should stay, readable with the sound off
        if not on <= t < off:
            continue
        if ("hook", say) not in _caps:
            _caps["hook", say] = hook_img(say)
        c, k = _caps["hook", say], 1 + .07 * math.exp(-(t - on) * 16)
        out_ = min(1, max(0, (off - t) / .12))
        c = cv2.resize(c, None, fx=k * max(.05, out_), fy=k * max(.05, out_), interpolation=cv2.INTER_AREA)
        over(img, c, (W - c.shape[1]) // 2, int(H * (y or s.get("say_y") or (.735 if c.shape[0] > 190 else .75)) - c.shape[0] / 2))


def hook_beats(ep, s):
    """The promise over the first shot: one line, or a list of lines that take turns while that shot lasts."""
    h = s.get("say") or ep.get("hook")
    if not h or s["seed"] and not s.get("say"):
        return []
    if isinstance(h, str):
        return [(h, s["start"], s["end"] if s.get("say") else HOOK_S)]
    at = [0] + [l["start"] for l in s["lines"][1:]]
    return [(x, a, b) for x, a, b in zip(h, at, at[1:] + [s["end"]])]


def thrown_in(ep, s, plate, fin, frames, emit, stills):
    """The bin from outside: somebody comes flying out of the sky and goes in."""
    body = Puppet(s["thrown"])
    for i in frames:
        if stills is not None and i not in stills:
            continue
        t = i / FPS
        a, line = t - s["start"], next((l for l in s["lines"] if l["start"] <= t < l["end"]), None)
        z, dy = 1 + .05 * a + (.10 * math.exp(-(a - acts.IN) * 9) if a > acts.IN else 0), 0
        if a > acts.IN:
            dy = 22 * math.exp(-(a - acts.IN) * 8) * math.sin((a - acts.IN) * 52)
        b, up = a - acts.IN - acts.PEEK, None
        if b > 0 and s["end"] - s["start"] > 1.9:
            look = [(.55 * math.sin(min(b, .5) * 12), 0), (.55 * math.sin(min(b, .5) * 12), 0)] if b < .5 else [(0, 0), (0, 0)]
            up = body.draw("A", "flat", look, 1, 1.0 if .62 < b < .72 else 0, "scared", .3)
        frame = acts.fall_in(plate, body.draw("D", "flat", [(.5 * math.sin(a * 30 + k), .5 * math.cos(a * 27)) for k in (0, 2)], 1, 0, "scared", .5), a, z, dy, up)
        img = fin(frame, i, "STREET CAM")
        clock(img, i)
        banner(ep, s, img, t, .13)
        captions(img, line, t - line["start"] if line else 0, line is not None, s["cap_y"])
        emit(img, i)


def meet_gary(ep, s, plate, fin, frames, emit, stills):
    """The bin lorry has a whole scene to himself."""
    def dress(frame, i, t):
        img = fin(frame, i, ROOM[s["room"]])
        clock(img, i)
        line = next((l for l in s["lines"] if l["start"] <= t < l["end"] + GAP), None)
        a = t - s["gary"]["named"]
        shown = s["gary"]["meet"] and 0 <= a < 2.2 and (s["gary"]["eat"] is None or t < s["gary"]["eat"])
        if shown:
            name_card(img, {"id": "gary", "who": "lid", "card": ["GARY", "Bin lorry. Eats whoever loses."]}, a, 2.0)
        banner(ep, s, img, t, .12)
        if s["gary"].get("label") and s["gary"]["eat"] is not None and gary.LAND <= t - s["gary"]["eat"] < gary.INHALE:      # who that is, until he is gone
            if "label" not in _caps:
                tag = Image.new("RGBA", (W, 200), (0, 0, 0, 0)); B.sticker(tag, s["gary"]["label"], W / 2, 100, 96, -3); _caps["label"] = to_bgra(tag)
            over(img, _caps["label"], 0, int(H * .655))
        captions(img, line, t - line["start"] if line else 0, line is not None and t < line["end"] and not shown, .585 if s["gary"]["stands"] else .262 if a < 0 else .712)
        emit(img, i)
    def says(t):
        """The mouth of whoever stands in front of him."""
        l = next((l for l in s["lines"] if s["gary"]["stands"] and l["start"] <= t < l["end"]), None)
        if l is None:
            return None
        lt = t - l["start"]
        return next((c["value"] for c in l["cues"] if c["start"] <= lt < c["end"]), "X"), float(l["lv"][min(len(l["lv"]) - 1, int(lt * FPS))])
    food = s["gary"]["food"]
    gary.scene(s, plate, Puppet("gary"), Puppet(food) if food else None, frames, stills, dress, says)


def captions(img, line, lt, talking, y=.262):
    if not talking:
        return
    g = next((g for g in line["caps"] if g["start"] <= lt < g["end"]), None)
    if g:
        act = max((k for k, w in enumerate(g["t"]) if w <= lt), default=0)
        who = CAST[line["who"]]
        ci = caption_img(g["words"], act, line.get("tag", ""), who["colour"], who["colour"] if line["who"] == "lid" else "#FFE44D")
        pop = 1 + .10 * max(0, 1 - (lt - g["start"]) / .10)
        if pop > 1.01:
            ci = cv2.resize(ci, None, fx=pop, fy=pop)
        over(img, ci, (W - ci.shape[1]) // 2, int(H * y - (pop - 1) * 80))


def shadow(p):
    """Only a dark shape and two eyes."""
    im = p.draw("X", "smirk", [(0, .1)] * len(p.eyes), 0); im[..., :3] = np.uint8([30, 40, 32])
    over(im, p.draw("X", "smirk", [(0, .1)] * len(p.eyes), 0, eyes_only=True), 0, 0)
    return im


def board(s, fin, f0, f1, emit, stills):
    """The vote board fills the screen while The Lid explains the rules."""
    faces = [(CAST[n]["label"], CAST[n]["colour"], Puppet(n)) if n[0] != "?" else (None, "#93A39A", Puppet(n[1:]) if n[1:] else None) for n in s["board"]]      # "?" is somebody they won't tell you about yet, "?dent" shows his shadow
    b = show.Board([(n, c, p and (shadow(p) if n is None else p.draw("X", "smirk", [(0, .1)] * len(p.eyes), 0))) for n, c, p in faces], *(s["board_says"] or []))
    for i in range(f0, f1):
        if stills is not None and i not in stills:
            continue
        t = i / FPS
        line = next((l for l in s["lines"] if l["start"] <= t < l["end"]), None)
        img = b(t, s["start"], s["end"])
        captions(img, line, t - line["start"] if line else 0, line is not None, .180)
        emit(img, i)


def blink(t, seed):
    """0 = open, 1 = shut. A quick blink every two to five seconds, never in step with anyone else."""
    r, at = random.Random(seed * 31 + 7), 0.0
    while at < t:
        at += r.uniform(1.6, 4.6)
        if at <= t < at + .16:
            return 1 - abs((t - at) / .08 - 1)
    return 0.0


def haze(room):
    """Soft shafts of light from the lamp or the gap in the lid, added once per shot."""
    b = np.zeros((H // 8, W // 8), np.float32)
    for x, wd, sl, g in ((.18, .10, .30, .8), (.42, .15, .22, 1.0), (.74, .08, .16, .7)):
        q = np.float32([[x - wd / 3, 0], [x + wd / 3, 0], [x + sl + wd, .86], [x + sl - wd, .86]]) * [W / 8, H / 8]
        m = np.zeros_like(b); cv2.fillConvexPoly(m, q.astype(np.int32), g); b += m
    b *= np.linspace(1, .12, b.shape[0])[:, None]
    b = cv2.resize(cv2.GaussianBlur(b, (0, 0), 5), (W, H), interpolation=cv2.INTER_CUBIC)
    col = (40, 24, 10) if room == "street" else (12, 24, 30)
    return np.clip(b[..., None] * np.float32(col), 0, 255).astype(np.uint8)


class Motes:
    """Dust hanging in the light. Cheap, and it makes a flat room feel like it has air in it."""
    def __init__(self, seed):
        r = random.Random(seed + 99)
        self.p = [(r.random(), r.random(), r.uniform(.6, 1.9), r.uniform(2, 6.5), r.random() * 9) for _ in range(34)]

    def __call__(self, frame, t, cx, cy, z, lit):
        for x, y, d, r, k in self.p:
            u = (x + .012 * t * d + .012 * math.sin(t * .7 + k)) % 1
            v = (y - .010 * t * d + .008 * math.cos(t * .9 + k)) % 1
            px, py = int((u - (cx - .5) * d - .5) * W * (1 + (z - 1) * d) + W / 2), int((v - (cy - .5) * d - .5) * H * (1 + (z - 1) * d) + H / 2)
            R = int(r * d * 1.6) + 2
            if R < px < W - R and R < py < H - R:
                a = (.16 + .16 * math.sin(t * 1.3 + k)) * (1 if lit > .5 else .4) / d ** .5
                roi = frame[py - R:py + R, px - R:px + R]
                g = np.mgrid[-R:R, -R:R].astype(np.float32)
                q = np.exp(-(g[0] ** 2 + g[1] ** 2) / (R * .42) ** 2)[..., None] * a
                roi[:] = np.clip(roi + q * np.float32([170, 225, 245]), 0, 255).astype(np.uint8)


def puff(frame, x, y, w, a, seed):
    """Dust kicked up by a landing, plus a few crumbs."""
    if a > .75:
        return
    r = random.Random(seed)
    x0, x1, y0, y1 = int(max(0, x - w * 1.3)), int(min(W, x + w * 1.3)), int(max(0, y - w * .55)), int(min(H, y + w * .16))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return
    gy, gx = np.mgrid[y0:y1:6, x0:x1:6].astype(np.float32)
    q = np.zeros_like(gx)
    for k in range(12):
        side = -1 if k % 2 else 1
        px = x + side * w * (.30 + (.25 + .55 * r.random()) * (1 - math.exp(-a * 7)))
        py = y - w * .22 * r.random() * (1 - math.exp(-a * 5)) - w * .02
        R = w * (.07 + .16 * r.random()) * (.6 + 1.3 * a)
        q += np.exp(-((gx - px) ** 2 + (gy - py) ** 2) / R ** 2) * .55
    q = cv2.resize(np.clip(q, 0, .8) * (1 - a / .75), (x1 - x0, y1 - y0))[..., None]
    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * (1 - q) + q * np.float32([120, 150, 160])).astype(np.uint8)
    for _ in range(9):
        vx, vy = r.uniform(-1, 1) * w * 1.5, -r.uniform(.8, 1.9) * w
        px, py = x + vx * a, y + vy * a + 2600 * a * a
        if py < y + 10:
            cv2.circle(frame, (int(px), int(py)), r.randint(4, 9), (60 + r.randint(0, 60), 110, 130), -1, cv2.LINE_AA)


def hook_img(text):
    """Two or three stacked black bars with the promise of the episode."""
    f, rows, cur = B.font(B.BLACK, 104 if len(text) < 15 else 74 if len(text) < 24 else 82), [], ""
    for w in text.split():
        if cur and f.getlength(cur + " " + w) > W - 150:
            rows.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    rows.append(cur)
    im = Image.new("RGBA", (W, 116 * len(rows) + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k, r in enumerate(rows):
        n = f.getlength(r)
        d.rounded_rectangle([W / 2 - n / 2 - 34, 8 + 116 * k, W / 2 + n / 2 + 34, 8 + 116 * k + 118], 14, fill="#FFE44D")
    for k, r in enumerate(rows):
        d.text((W / 2, 8 + 116 * k + 59), r, font=f, fill="#101010", anchor="mm")
    return to_bgra(im)


def name_card(img, line, lt, dur):
    """The reality-show introduction: a strip with who they are and what they were."""
    who = next((c for c in CAST.values() if isinstance(c, dict) and c.get("label") == line["card"][0]), CAST[line["who"]])      # sometimes it introduces someone else
    key = ("card", line["id"])
    if key not in _caps:
        w, h = W - 120, 214
        im = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.polygon([(34, 30), (w + 26, 14), (w + 10, h + 14), (20, h + 26)], fill=(0, 0, 0, 150))
        d.polygon([(20, 14), (w + 14, 0), (w, h), (6, h + 12)], fill=(16, 18, 16, 238))
        d.polygon([(20, 14), (48, 13), (34, h + 11), (6, h + 12)], fill=who["colour"])
        name, fact = line["card"]
        sz = 96
        while B.font(B.BLACK, sz).getlength(name) > w - 130:
            sz -= 4
        d.text((76, 16), name, font=B.font(B.BLACK, sz), fill=who["colour"])
        fz = 48
        while B.font(B.BLACK, fz).getlength(fact) > w - 120:
            fz -= 2
        d.text((74, 132), fact, font=B.font(B.BLACK, fz), fill="white")
        _caps[key] = to_bgra(im)
    c = _caps[key]
    a, b = min(1, max(0, (lt + .05) / .22)), min(1, max(0, (dur + GAP - lt) / .16))
    k = (1 - (1 - a) ** 3) * b
    x = int(40 - (1 - k) * (W + 60))
    x0 = max(0, -x)
    if x0 < c.shape[1] - 4:
        over(img, c[:, x0:], x + x0, int(H * .672))


def sparks(frame, x, y, r, rng):
    for _ in range(rng.randint(3, 6)):
        a, px, py = rng.uniform(-math.pi, 0), x + rng.uniform(-.8, .8) * r, y
        pts = [(px, py)]
        for _ in range(4):
            a += rng.uniform(-.9, .9)
            px += math.cos(a) * r * .33; py += math.sin(a) * r * .33
            pts.append((px, py))
        pts = np.int32(pts)
        cv2.polylines(frame, [pts], False, (80, 210, 255), 9, cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, (240, 255, 255), 4, cv2.LINE_AA)


def whip(img, i, u):
    """A CCTV channel change: the new picture rolls down into place behind a bright bar of tape noise, colours split, scan lines heavy."""
    k = (1 - u) ** 2
    out = np.roll(img, int(H * .62 * k), 0)
    out = cv2.addWeighted(out, .5, cv2.blur(out, (1, 2 * int(60 * k) + 1)), .5, 0)
    d = int(34 * k)
    if d:
        out[..., 2], out[..., 0] = np.roll(out[..., 2], d, 1), np.roll(out[..., 0], -d, 1)
    y, rng = np.arange(H), np.random.default_rng(i)
    skew = (46 * k * np.sin(y / 90 + i) + rng.normal(0, 10 * k, H // 12 + 1).repeat(12)[:H])
    out = cv2.remap(out, (np.arange(W, dtype=np.float32)[None] + skew[:, None]).astype(np.float32), np.repeat(y[:, None], W, 1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[::6] = (out[::6] * (1 - .55 * k)).astype(np.uint8); out[1::6] = (out[1::6] * (1 - .55 * k)).astype(np.uint8)
    at, h = int(H * (.05 + .95 * (.62 * k)) % H), int(40 + 150 * k)
    bar = cv2.resize(rng.integers(60, 256, (h // 5 + 1, W // 14 + 1), np.uint8), (W, h), interpolation=cv2.INTER_NEAREST)
    a, b = max(0, at - h // 2), min(H, at + h // 2)
    w = (np.sin(np.linspace(0, math.pi, h)) * min(1, k * 3))[:b - a, None, None]
    out[a:b] = (out[a:b] * (1 - w) + bar[:b - a, :, None] * w).astype(np.uint8)
    return out


def clock(img, i):
    s = 23 * 3600 + 47 * 60 + 12 + i // FPS
    txt = f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"
    if txt not in _caps:
        im = Image.new("RGBA", (330, 80), (0, 0, 0, 0))
        B.outlined(ImageDraw.Draw(im), (320, 10), txt, B.font(B.MONO, 40), "white", "black", 3, anchor="ra")
        _caps[txt] = to_bgra(im)
    over(img, _caps[txt], W - 386, 122)


def big_text(lines, sizes, colours, y0):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d, y = ImageDraw.Draw(im), y0
    for tx, sz, col in zip(lines, sizes, colours):
        f = B.font(B.BLACK, sz)
        while f.getlength(tx) > W - 120:
            sz -= 4; f = B.font(B.BLACK, sz)
        B.outlined(d, (W / 2, y), tx, f, col, "black", max(10, sz // 9), anchor="mt"); y += int(sz * 1.18)
    return to_bgra(im)


def sting(ep, s, t, fin, i):
    """The lid slams shut on the camera: two halves of green plastic, then the title."""
    if "sting" not in _caps:
        lid = np.zeros((H, W, 3), np.uint8)
        yy = np.linspace(0, 1, H)[:, None]
        lid[:] = (np.array([38, 74, 24])[None, None] * (0.55 + .75 * np.sin(yy * math.pi)[..., None])).astype(np.uint8)
        for x in range(60, W, 150):
            cv2.rectangle(lid, (x, 0), (x + 46, H), (30, 60, 20), -1); cv2.line(lid, (x, 0), (x, H), (70, 120, 48), 4)
        rng = np.random.default_rng(1)
        lid = cv2.add(lid, cv2.resize(rng.integers(0, 22, (H // 3, W // 3, 3), np.uint8), (W, H)))
        _caps["sting"] = lid
        _caps["title"] = big_text(["BIN", "NIGHT", *ep.get("title_says", [f"DAY {ep['day']}"])], [330, 330] + ([150] if not ep.get("title_says") else [118, 118]), ["white", "#1DB954"] + ["#FFE44D"] * 2, 520)
    first = s["start"] == 0 and s["kind"] == "sting"                      # as the very first picture it is already there, and readable
    t += .18 * first
    lid, k = _caps["sting"], min(1.0, (t / .18)) ** 2
    img = np.zeros((H, W, 3), np.uint8)
    hh = int(H / 2 * k)
    img[:hh], img[H - hh:] = lid[H // 2 - hh:H // 2], lid[H // 2:H // 2 + hh]
    if k >= 1:
        cv2.line(img, (0, H // 2), (W, H // 2), (8, 14, 6), 16)
        a = t - .18
        sh = 26 * math.exp(-a * 11)
        img = np.roll(img, (int(sh * math.sin(a * 90)), int(sh * math.cos(a * 70))), (0, 1))
        z = 1 + (.02 if first else .55) * math.exp(-a * (7 if first else 16)) + .03 * a
        ti = cv2.warpAffine(_caps["title"], np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]]), (W, H))
        over(img, ti, 0, 0)
    img = cv2.addWeighted(img, 1, fin.noise[i % 6], .7, -90)
    return cv2.multiply(img, fin.v, scale=1 / 255)


EIGHT_S, WRONG = 1.50, .70


def eight(ep, s, t, fin, i):
    """The card from the opening again, "7 HOUSEMATES", until somebody scratches the number out."""
    if ("eight", 0) not in _caps:
        for k, (n, col) in enumerate((("7", "white"), ("8", "#FF3B30"))):
            _caps["eight", k] = big_text([n, s["text"]], [700, 124], [col, "#FFE44D"], 420)
    r, a = np.random.default_rng(i), t - WRONG
    sting(ep, s, 1, fin, i)
    img = _caps["sting"].copy()
    wrong = a >= 0 and not (.10 < a < .16)                                # it flickers back once
    z = 1 + (.35 * math.exp(-a * 15) if wrong else .10 * math.exp(-t * 12)) + .03 * t
    over(img, cv2.warpAffine(_caps["eight", int(wrong)], np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H * .42 * (1 - z)]]), (W, H)), 0, 0)
    if not wrong and a > -.30:                                            # somebody crosses the number out first
        for q, (x0, y0, x1, y1) in enumerate(((.24, .46, .78, .24), (.22, .27, .80, .45), (.20, .37, .82, .33))):
            k = min(1.0, max(0.0, (a + .30 - q * .09) / .09))
            if k:
                cv2.line(img, (int(W * x0), int(H * y0)), (int(W * (x0 + (x1 - x0) * k)), int(H * (y0 + (y1 - y0) * k))), (40, 48, 255), 34, cv2.LINE_AA)
    e = math.exp(-abs(a) * (22 if a < 0 else 7))                          # the picture tears around that moment, colours apart
    if e > .04:
        for _ in range(int(4 + 22 * e)):
            y, h = int(r.integers(0, H - 10)), int(r.integers(8, 120)); img[y:y + h] = np.roll(img[y:y + h], int(r.normal(0, 190 * e)), 1)
        d = int(34 * e); img[..., 2] = np.roll(img[..., 2], d, 1); img[..., 0] = np.roll(img[..., 0], -d, 1)
    return cv2.multiply(cv2.addWeighted(img, 1, fin.noise[i % 6], .7, -90), fin.v, scale=1 / 255)


def words(ep, s, t, fin, i):
    """One sentence, big, landing row by row."""
    sting(ep, s, 1, fin, i)
    img, n = _caps["sting"].copy(), len(s["text"])
    for k, tx in enumerate(s["text"]):
        a = t - .07 * k
        if a < 0:
            continue
        if ("words", tx) not in _caps:
            _caps["words", tx] = big_text([tx], [172], ["#FFE44D" if k == n - 1 else "white"], 330 + 205 * k)
        z, cy = 1 + .45 * math.exp(-a * 18) + .02 * t, 415 + 205 * k
        over(img, cv2.warpAffine(_caps["words", tx], np.float32([[z, 0, W / 2 * (1 - z)], [0, z, cy * (1 - z)]]), (W, H)), 0, 0)
    return cv2.multiply(cv2.addWeighted(img, 1, fin.noise[i % 6], .7, -90), fin.v, scale=1 / 255)


def back(ep, s, t, fin, i):
    """Rewind: the bin's green plastic tearing past, and where we are going."""
    img = np.zeros((H, W, 3), np.uint8); r = np.random.default_rng(i)
    y = np.arange(H); u = (y * 3 - int(t * 9000)) % 700
    img[:] = (np.float32([52, 88, 30]) * (.35 + .65 * (u < 330))[:, None, None]).astype(np.uint8)
    for _ in range(26):                                                   # torn lines of tape
        a, h = int(r.integers(0, H)), int(r.integers(2, 26)); img[a:a + h] = np.roll(img[a:a + h], int(r.integers(-300, 300)), 1) // 2 + r.integers(0, 140, (min(h, H - a), W, 1), dtype=np.uint8)
    if "back" not in _caps:
        im = Image.new("RGBA", (W, 700), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        for k in (0, 1):
            x = W // 2 - 130 + k * 130; d.polygon([(x + 120, 20), (x + 120, 200), (x, 110)], fill="white", outline="black", width=8)
        B.sticker(im, s["text"], W / 2, 380, 100, -3, fg="black", bg="#FFE44D")
        _caps["back"] = to_bgra(im)
    k = 1 + .5 * math.exp(-t * 18)
    c = cv2.resize(_caps["back"], None, fx=k, fy=k); over(img, c, (W - c.shape[1]) // 2 + int(r.integers(-9, 10)), int(H * .47 - c.shape[0] / 2))
    return cv2.multiply(cv2.addWeighted(img, 1, fin.noise[i % 6], 1, -128), fin.v, scale=1 / 255)


def card_hops(dur):
    return [.30 + .17 * k for k in range(int((dur - .30) / .17))]


def grid(n):
    """Three rows of faces take the same height as two: under them the apps write their own words."""
    return 1.1 if n <= 3 else 1.0 if n <= 8 else .68


def card(ep, s, t, fin, i):
    sting(ep, s, 1, fin, i)
    img = _caps["sting"].copy()
    if "card" not in _caps:
        up = ep.get("end_faces")
        if up:                                                            # the sticker under the faces already asks for a name
            s = {**s, "text": [x for x in s["text"] if x not in ("COMMENT", "ONE NAME", "VOTE NOW", "COMMENT NOW")]}
        _caps["card"] = big_text(s["text"], [150] * len(s["text"]), (["white", "#FFE44D"] * 4)[:len(s["text"])], int(H * .5 - 90 * len(s["text"])) if not up else 270)
        if up:                                                            # faces and names, so it takes one word to answer
            faces_ = show.line_up([(CAST[n]["label"], CAST[n]["colour"], (q := Puppet(n)).draw("X", CAST[n]["rest"], [(0, .1)] * len(q.eyes), 0, 0, NATURE[n])) for n in up], [CAST[n]["label"] for n in ep.get("gone", [])])
            g = grid(len(up)); faces_ = cv2.resize(faces_, None, fx=g, fy=g, interpolation=cv2.INTER_AREA)
            over(_caps["card"], faces_, (W - faces_.shape[1]) // 2, 716)
            tag = Image.new("RGBA", (W, 180), (0, 0, 0, 0)); B.sticker(tag, "COMMENT A NAME", W / 2, 90, 84 if len(up) > 3 else 74, -2)
            over(_caps["card"], to_bgra(tag), 0, 716 + int(316 * -(-len(up) // 4) * grid(len(up))) + 10)
    z, face = 1 + .4 * math.exp(-t * 14) + .012 * t, _caps["card"]
    k, up = sum(a <= t for a in card_hops(s["end"] - s["start"])), ep.get("end_faces")
    if k and up:
        left = [j for j, n in enumerate(up) if n not in ep.get("gone", [])]
        order = random.Random(ep.get("day", 1)).sample(left, len(left))
        x0, y0, x1, y1 = show.face_box(order[(k - 1) % len(order)], len(up))
        g = grid(len(up))
        face = face.copy(); cv2.rectangle(face, (int(W / 2 + (x0 - W / 2) * g) - 5, int(716 + y0 * g) - 5), (int(W / 2 + (x1 - W / 2) * g) + 5, int(716 + y1 * g) + 5), (40, 40, 235, 255), 14, cv2.LINE_AA)
    over(img, cv2.warpAffine(face, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]]), (W, H)), 0, 0)
    img = cv2.addWeighted(img, 1, fin.noise[i % 6], .7, -90)
    return cv2.multiply(img, fin.v, scale=1 / 255)


# ---------- main ----------
def main():
    ep, vdir, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    shots, cues, total = plan(ep, vdir)
    print(f"{ep['id']}: {total:.1f} s, {len(shots)} shots")
    if "--stills" in sys.argv:
        want = {int(float(x) * FPS) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")}
        for si, s in enumerate(shots):
            if any(s["start"] * FPS <= f < s["end"] * FPS for f in want):
                render_shot((ep, s, si, os.path.splitext(out)[0], want))
        return
    tmp = tempfile.mkdtemp()
    jobs = [(ep, s, si, f"{tmp}/{si:02d}.mp4", None) for si, s in enumerate(shots)]
    jobs.sort(key=lambda j: j[1]["start"] - j[1]["end"])
    n = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else os.cpu_count()
    with mp.get_context("spawn").Pool(n) as pool:
        for r in pool.imap_unordered(render_shot, jobs):
            print("shot", os.path.basename(r), flush=True)
    S.write(S.mix(shots, cues, total, load_wav), f"{tmp}/mix.wav")
    open(f"{tmp}/l.txt", "w").write("".join(f"file '{tmp}/{si:02d}.mp4'\n" for si in range(len(shots))))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{tmp}/l.txt", "-i", f"{tmp}/mix.wav",
                    "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out], check=True)
    shutil.rmtree(tmp)
    print("wrote", out)


if __name__ == "__main__":
    main()
