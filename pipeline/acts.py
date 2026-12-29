"""Everybody's habit, so a viewer knows them on sight: Dent steams, Margo gleams, Skye takes a selfie, Tally prints, Watts runs out of charge.
Also the two pictures from outside the house: somebody being thrown in the bin, and a memory of home."""
import math, random
import cv2
import numpy as np
from PIL import Image, ImageDraw
import bincam_overlay as B
from paint import over, to_bgra

W, H = 1080, 1920
IN = .62                                                        # seconds until the thrown one disappears into the bin
RIM = (.49, .392)                                                 # where the mouth of the bin is on the street picture (frame units)
# who: (habit, the moods that set it off, how many times a night)
HABIT = {"dent": ("steam", ("angry",), 2), "margo": ("gleam", ("posh", "smug", "scared", None), 1), "skye": ("selfie", ("happy", "smug", None), 2),
         "tally": ("print", None, 99), "watts": ("charge", None, 3), "krispin": ("crinkle", ("scared", "angry"), 3), "nana_peel": ("confetti", ("happy",), 1)}


def usual(line, shot, shots):
    """The habit this line sets off, if any."""
    h = HABIT.get(line["who"])
    if not h or shot.get("wall") or shot.get("gary") or line["who"] not in [c[0] for c in shot["cast"]] or shot.get("light") == "dark":
        return None
    seen = sum(l.get("act") == h[0] for s in shots for l in s.get("lines", []))
    return h[0] if (h[1] is None or line.get("mood") in h[1]) and seen < h[2] else None


def sounds(act, t, dur):
    if act == "print":
        return [("print", t + k) for k in np.arange(.05, max(.1, dur - .25), .34)]
    return {"steam": [("dent", t - .03), ("steam", t + .10)], "gleam": [("clink", t + .02), ("ting", t + .22)], "selfie": [("shutter", t + dur * .82)],
            "charge": [("lowbat", t + .05), ("lowbat", t + dur * .6), ("zap", t + dur * .8)], "crinkle": [("shuffle", t), ("shuffle", t + .12), ("shuffle", t + .30)],
            "confetti": [("toot", t + dur * .72)]}.get(act, [])


def shake(act, a):
    return {"steam": 7 * math.sin(a * 80), "crinkle": 4 * math.sin(a * 66) * math.exp(-a), "charge": 5 * math.sin(a * 90)}.get(act, 0)


_art = {}


def battery():
    if "bat" not in _art:
        im = Image.new("RGBA", (330, 150), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([6, 16, 176, 124], 22, fill=(14, 14, 14, 235), outline="white", width=9)
        d.rounded_rectangle([180, 50, 196, 92], 6, fill="white")
        d.rounded_rectangle([24, 34, 44, 106], 7, fill="#FF2A2A")
        B.outlined(d, (210, 70), "1%", B.font(B.BLACK, 76), "#FF4A3D", "black", 9, anchor="lm")
        _art["bat"] = to_bgra(im)
    return _art["bat"]


def star(frame, x, y, r, k):
    """A four-pointed glint."""
    if k <= 0:
        return
    R = int(r * 1.6)
    x0, y0, x1, y1 = max(0, int(x) - R), max(0, int(y) - R), min(W, int(x) + R), min(H, int(y) + R)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = np.abs(gx - x), np.abs(gy - y)
    q = np.exp(-dx / (r * .07) - dy / (r * .42)) + np.exp(-dy / (r * .07) - dx / (r * .42)) + .6 * np.exp(-(dx ** 2 + dy ** 2) / (r * .22) ** 2)
    roi = frame[y0:y1, x0:x1]
    roi[:] = np.clip(roi + (np.clip(q, 0, 1) * k * 255)[..., None], 0, 255).astype(np.uint8)


def cloud(frame, x, y, r, a, col=(225, 232, 235)):
    if a <= .02 or r < 4:
        return
    x0, y0, x1, y1 = max(0, int(x - r * 1.6)), max(0, int(y - r * 1.6)), min(W, int(x + r * 1.6)), min(H, int(y + r * 1.6))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    gy, gx = np.mgrid[y0:y1:4, x0:x1:4].astype(np.float32)
    q = cv2.resize(np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (r * .72) ** 2) * a, (x1 - x0, y1 - y0))[..., None]
    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * (1 - q) + q * np.float32(col)).astype(np.uint8)


def draw(frame, act, a, dur, x, top, w, rng):
    """x, top, w: middle, top edge and width of whoever is talking, on screen. a: seconds into their line."""
    if act == "steam":                                          # two jets out of the top, and he sees red
        for side in (-1, 1):
            for k in range(7):
                u = (a * 1.9 + k / 7) % 1
                cloud(frame, x + side * w * (.20 + .62 * u), top + w * .10 - w * .75 * u ** .8, w * (.05 + .17 * u), .62 * (1 - u) * min(1, a * 6))
        return np.clip(frame * np.float32([.86, .86, 1.0]) + np.float32([0, 0, 24]) * (.6 + .4 * math.sin(a * 18)), 0, 255).astype(np.uint8)
    if act == "gleam":
        for at, dx, dy, s in ((.18, .30, .16, 1), (.52, -.27, .34, .65), (dur * .8, .30, .16, 1)):
            star(frame, x + dx * w, top + dy * w, w * .62 * s, max(0, 1 - abs(a - at) / .17))
    if act == "selfie":
        k = max(0.0, 1 - abs(a - dur * .82 - .05) / .16)
        if k:
            return cv2.addWeighted(frame, 1 - .85 * k, np.full_like(frame, 255), .85 * k, 0)
    if act == "charge":
        c = battery()
        k = min(1.0, a / .12) * w / 560
        if k > .1 and int(a * 5) % 5 != 4:
            c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            side = x - w * .62 - c.shape[1] if x > W / 2 else x + w * .62      # beside the head, on the roomier side, clear of the captions
            over(frame, c, int(min(max(20, side), W - c.shape[1] - 20)), int(top + w * .42))
    if act == "confetti":
        r, b = random.Random(4), a - dur * .72
        if b > 0:
            for _ in range(70):
                vx, vy, sp = r.uniform(-1, 1), r.uniform(.5, 1.5), r.uniform(-9, 9)
                px, py = x + vx * w * (.2 + 1.5 * (1 - math.exp(-b * 3))), top + w * .3 - vy * 1500 * b * math.exp(-b * 1.3) + 1250 * b * b
                q = cv2.boxPoints(((px, py), (22, 11 * abs(math.cos(b * sp * 1.4)) + 2), sp * b * 60))
                cv2.fillPoly(frame, [np.int32(q)], r.choice([(80, 90, 255), (80, 228, 255), (255, 170, 90), (120, 255, 140), (216, 138, 255)]), cv2.LINE_AA)
    return frame


PEEK = .30                                                      # from landing to looking out


def fall_in(plate, body, a, z, dy, up=None):
    """Somebody tumbling out of the night into an open bin. The front of the bin hides them once they are past its rim."""
    M = np.float32([[z, 0, W / 2 - plate.shape[1] / 2 * z], [0, z, H / 2 - plate.shape[0] / 2 * z + dy]])
    frame = cv2.warpAffine(plate, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rx, ry = (RIM[0] - .5) * W * 1.16 * z + W / 2, (RIM[1] - .5) * H * 1.16 * z + H / 2 + dy
    if a < IN + .12:
        front = frame.copy()
        u = min(1.12, .42 + .58 * a / IN)                       # already in the air on the first frame, so nobody looks at an empty bin
        y = -260 + (ry + 330 + 260) * u ** 1.5
        x = rx + 330 * (1 - u)
        k = 430 / body.shape[1] * (1.25 - .35 * min(1, u))
        R = cv2.getRotationMatrix2D((body.shape[1] / 2, body.shape[0] / 2), 300 * (1 - u) + 12, k)
        R[:, 2] += [x - body.shape[1] / 2, y - body.shape[0] / 2]
        pm = body.copy(); pm[..., :3] = (pm[..., :3].astype(np.uint16) * pm[..., 3:4] // 255).astype(np.uint8)
        sp = cv2.warpAffine(pm, R, (W, H), flags=cv2.INTER_AREA)
        sp = cv2.blur(sp, (1, 1 + 2 * int(12 * min(1, u))))                     # speed
        frame = np.clip(sp[..., :3].astype(np.uint16) + frame.astype(np.uint16) * (255 - sp[..., 3:4].astype(np.uint16)) // 255, 0, 255).astype(np.uint8)
        frame[int(ry):] = front[int(ry):]
    if up is not None:                                          # and then they look out over the edge
        g = min(1.0, (a - IN - PEEK) / .30)
        g = 1 - (1 - g) ** 3 + .10 * math.sin(g * math.pi)
        k = 520 / up.shape[1] * z
        x, y = rx + 5 * math.sin(a * 47), ry + 40 + up.shape[0] * k * (.5 - .72 * g)
        front = frame.copy()
        R = cv2.getRotationMatrix2D((up.shape[1] / 2, up.shape[0] / 2), 3 * math.sin(a * 5), k)
        R[:, 2] += [x - up.shape[1] / 2, y - up.shape[0] / 2]
        pm = up.copy(); pm[..., :3] = (pm[..., :3].astype(np.uint16) * pm[..., 3:4] // 255).astype(np.uint8)
        sp = cv2.warpAffine(pm, R, (W, H), flags=cv2.INTER_AREA)
        frame = np.clip(sp[..., :3].astype(np.uint16) + frame.astype(np.uint16) * (255 - sp[..., 3:4].astype(np.uint16)) // 255, 0, 255).astype(np.uint8)
        frame[int(ry) + 4:] = front[int(ry) + 4:]
    b = a - IN
    if 0 <= b < .7:                                             # rubbish jumps out as they land
        r = random.Random(8)
        for k in range(26):
            vx, vy = r.uniform(-1, 1), r.uniform(.4, 1.2)
            px, py = rx + vx * 620 * b + vx * 150, ry - vy * 1150 * b + 2100 * b * b
            if py < ry + 6:
                q = cv2.boxPoints(((px, py), (r.randint(10, 34), r.randint(8, 18)), b * r.uniform(-700, 700)))
                cv2.fillPoly(frame, [np.int32(q)], r.choice([(210, 220, 225), (90, 150, 190), (70, 170, 90), (60, 70, 200)]), cv2.LINE_AA)
        cloud(frame, rx, ry - 40, 330 * (.5 + b), .45 * (1 - b / .7), (120, 140, 145))
    return frame


def memory(frame, a, dur):
    """How it looked before the bin: warm, soft, edges melting away. No camera marks, because nobody was filming."""
    soft = cv2.resize(cv2.GaussianBlur(cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 7), (W, H))
    out = cv2.addWeighted(frame, .80, soft, .38, 4)
    if "edge" not in _art:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot((xx - W / 2) / (W * .60), (yy - H / 2) / (H * .56))
        _art["edge"] = np.clip((d - .72) / .42, 0, 1)[..., None] ** 1.4
    e = _art["edge"]
    grey = out.mean(2, keepdims=True)
    out = (grey + (out - grey) * .62) * np.float32([.98, 1.0, 1.0]) * (1 - e) + np.float32([196, 226, 246]) * e
    k = max(0.0, 1 - a / .16) + max(0.0, 1 - (dur - a) / .10)
    return np.clip(out * (1 - k) + 252 * k, 0, 255).astype(np.uint8)


def photos(plate, faces):
    """Black and white pictures of everyone who has been eaten, pinned up on the lounge wall. The house gets emptier and the wall gets fuller."""
    h, w = plate.shape[:2]
    for k, face in enumerate(faces[:7]):
        pw, ph = int(w * .105), int(w * .128)
        im = np.zeros((ph + 24, pw + 24, 4), np.uint8)
        im[12:-12, 12:-12] = (222, 230, 232, 255)
        im[20:20 + int(ph * .72), 20:-20, :3] = (70, 74, 72)
        u = min((pw - 22) / face.shape[1], ph * .68 / face.shape[0])
        f = cv2.resize(face, None, fx=u, fy=u, interpolation=cv2.INTER_AREA)
        f[..., :3] = (f[..., :3].mean(2, keepdims=True) * .9).astype(np.uint8)
        over(im, f, (im.shape[1] - f.shape[1]) // 2, 20 + int(ph * .72) - f.shape[0])
        cv2.line(im, (22, ph - 2), (im.shape[1] - 24, 22), (36, 36, 214, 255), 5, cv2.LINE_AA)
        M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), (-7, 5, -3, 8, -6, 4, -8)[k], 1)
        im = cv2.warpAffine(im, M, im.shape[1::-1], flags=cv2.INTER_LINEAR)
        cv2.circle(im, (im.shape[1] // 2, 15), 5, (40, 40, 220, 255), -1, cv2.LINE_AA)
        x, y = ((.27, .392), (.40, .388), (.53, .384), (.33, .318), (.47, .312), (.61, .318), (.20, .33))[k]
        over(plate, im, int(w * x - im.shape[1] / 2), int(h * y - im.shape[0] / 2))
