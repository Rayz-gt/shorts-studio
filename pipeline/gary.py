"""Gary, the bin lorry. He rolls up out of the dark, opens his eyes, and eats whoever lost."""
import math, random
import cv2
import numpy as np
from paint import over

W, H, FPS = 1080, 1920, 30
SPLIT = .508                                                     # where his cab opens: between the second and third bar of the grille
LAMPS, BEACONS = ((.162, .695), (.843, .695)), ((.237, .03), (.768, .03))
EAT_S = 3.3                                                      # from the food landing in the road to the burp
LAND, INHALE, BITE, BURP = .22, .95, 1.22, 2.35
SPIT = 1.86                                                      # a cushion he didn't fancy comes back out


_bits = {}


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Gary:
    """`body` is his Puppet: the photograph, his googly eyes and his eyebrows. The mouth is built here."""
    def __init__(self, body):
        self.p = body
        self.p.lids = [np.float32([58, 104, 62])] * 2             # his eyelids are cab-green steel
        self.w, self.h = body.w, body.h
        self.cut = int(self.h * SPLIT)
        self.gap = int(self.h * .34)
        self.tooth = self.teeth()

    def teeth(self):
        """One row of steel teeth, pointing down, with rust at the root."""
        w, h, n = int(self.w * .80), int(self.h * .085), 9
        s = 3
        a = np.zeros((h * s, w * s, 4), np.uint8)
        for k in range(n):
            x0, x1, m = [int(w * s * (k + v) / n) for v in (.03, .97, .5)]
            cv2.fillPoly(a, [np.int32([(x0, 0), (x1, 0), (m, h * s - 4)])], (196, 208, 204, 255), cv2.LINE_AA)
            cv2.fillPoly(a, [np.int32([(m, 0), (x1, 0), (m, h * s - 4)])], (112, 126, 122, 255), cv2.LINE_AA)
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        rust = np.linspace(1, 0, h)[:, None, None] ** 1.6 * .75
        a[..., :3] = (a[..., :3] * (1 - rust) + np.float32([24, 48, 88]) * rust).astype(np.uint8)
        return a

    def throat(self, gap, food=None):
        """Everything between his lips: the dark, a tongue, and whatever is on its way down."""
        w = int(self.w * .80)
        im = np.zeros((gap, w, 4), np.uint8)
        yy, xx = np.mgrid[0:gap, 0:w].astype(np.float32)
        d = np.hypot((xx - w / 2) / (w * .5), (yy - gap * .55) / max(60, gap * .75))
        im[..., :3] = np.clip((.12 + .55 * np.clip(d, 0, 1) ** 2)[..., None] * np.float32([26, 22, 104]), 0, 255)
        im[..., 3] = 255
        if gap > self.h * .12:
            ty = int(gap * 1.02)
            cv2.ellipse(im, (w // 2, ty), (int(w * .30), int(gap * .40)), 0, 180, 360, (78, 66, 190, 255), -1, cv2.LINE_AA)
            cv2.ellipse(im, (w // 2, ty), (int(w * .30), int(gap * .40)), 0, 200, 290, (120, 110, 226, 255), 5, cv2.LINE_AA)
            cv2.line(im, (w // 2, ty - int(gap * .34)), (w // 2, gap), (48, 38, 130, 255), 6, cv2.LINE_AA)
        if food is not None:
            over(im, food, (w - food.shape[1]) // 2, int(gap * .56 - food.shape[0] / 2))
        over(im, self.tooth, 0, 0)
        over(im, self.tooth[::-1, ::-1], 0, gap - self.tooth.shape[0])
        im[:max(4, gap // 9), :, :3] //= 3
        return im

    def draw(self, wide, pupils, closed=0.0, mood="calm", food=None, slide=0):
        """wide: 0 shut to 1 as far as it goes. Returns the sprite; its feet are on the bottom edge."""
        gap = int(self.h * .05 + (self.gap - self.h * .05) * wide)
        face = self.p.draw("X", None, pupils, 0, closed, mood)
        im = np.zeros((self.h + self.gap, self.w, 4), np.uint8)
        top = self.gap + self.cut                                 # the bottom lip never moves
        throat = self.throat(gap + 12, food)
        over(im, throat, int(self.w * .10), top - gap - 6)
        low = face[self.cut:].copy()
        low[:10, :, :3] = low[:10, :, :3] // 3
        over(im, low, 0, top)
        up = face[:self.cut].copy()
        up[-8:, :, :3] = up[-8:, :, :3] // 3
        over(im, up, slide, self.gap - gap)
        return im


def glow(shape, spots):
    """Soft additive light. spots: (x, y, radius, (b, g, r))"""
    yy, xx = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
    g = np.zeros((*yy.shape, 3), np.float32)
    for x, y, r, c in spots:
        q = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / r ** 2) + .28 * np.exp(-np.abs(yy - y) / (r * .12) - np.abs(xx - x) / (r * 2.6))
        g += q[..., None] * np.float32(c)
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)


def place(frame, sprite, x, foot, k, light=1.0):
    s = cv2.resize(sprite, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if light < 1:
        s[..., :3] = cv2.convertScaleAbs(s[..., :3], alpha=light)
    over(frame, s, int(x - s.shape[1] / 2), int(foot - s.shape[0]))


def censor(p):
    """Big grey squares over somebody's whole body, and a question mark."""
    h, w = p.shape[:2]; n = 9; m = max(2, round(n * h / w))
    a = cv2.resize(p, (n, m), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = a[..., :3].mean(2, keepdims=True)
    a[..., :3] = np.clip(70 + g * .45 + 40 * ((np.add.outer(np.arange(m), np.arange(n)) % 2)[..., None] - .5), 0, 255); a[..., 3] = 255 * (a[..., 3] > 50)
    a = cv2.resize(a.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).copy()
    k = h / 48; (tw, th), _ = cv2.getTextSize("?", cv2.FONT_HERSHEY_DUPLEX, k, int(k * 4))
    for c, q in (((20, 20, 20, 255), 9), ((80, 230, 255, 255), 4)):
        cv2.putText(a, "?", ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_DUPLEX, k, c, int(k * q), cv2.LINE_AA)
    return a


class Bits:
    """Stuffing, splinters and dust, thrown out of his mouth when he bites."""
    def __init__(self, seed, colours):
        r = random.Random(seed)
        self.b = [(r.uniform(-1, 1), r.uniform(.2, 1.25), r.randint(7, 26), r.uniform(-9, 9), r.choice(colours), r.random()) for _ in range(60)]

    def __call__(self, frame, a, x, y):
        if not 0 <= a < 1.5:
            return
        for vx, vy, r, spin, c, late in self.b:
            u = a - late * .18
            if u < 0:
                continue
            px, py = x + vx * 330 + vx * 900 * u, y - vy * 900 * u + 2300 * u * u
            q = cv2.boxPoints(((px, py), (r * 1.7, r), spin * u * 60))
            cv2.fillPoly(frame, [np.int32(q)], c, cv2.LINE_AA)


def scene(s, plate, body, food, frames, stills, dress, says):
    """s["gary"]: named = when he is introduced, eat = when the food lands (or None).
    stands = the food is in the road from the start, saying its last words. food is the Puppet he eats, says(t) its mouth. dress(frame, i, t) adds the camera look, captions and name card, and saves the frame."""
    g, plan = Gary(body), s["gary"]
    named, eat = plan["named"], plan.get("eat")
    bits = Bits(s["seed"], plan.get("crumbs") or [(120, 190, 226), (90, 160, 205), (225, 232, 236), (52, 84, 120)])
    K = W * .92 / g.w
    for i in frames:
        if stills is not None and i not in stills:
            continue
        t = i / FPS
        a, e = t - named, t - eat if eat is not None else -9.0
        up = a >= 0
        roll = ease((t - s["start"]) / max(.3, named - s["start"]))
        k = K * ((.34 + .40 * roll) if not up else 1 + .10 * math.exp(-a * 9))
        foot = H * (.70 + .10 * roll) if not up else H * .845
        rumble = 5 * math.sin(t * 47) + 3 * math.sin(t * 71)
        shake = 26 * math.exp(-a * 7) * math.sin(a * 60) if up else 0
        wide, look, closed, mood, slide, inside = 0.0, [(0, .15)] * 2, 1.0, "calm", 0, None
        if up:                                                   # his eyes snap open, and he grins
            closed = 1 - ease(a / .12)
            wide = .55 * ease(a / .16) * (1 - ease((a - .5) / .35)) + .10
            j = 1.1 * math.exp(-a * 3.2)
            look = [(j * math.sin(a * 31 + q), .1 + j * math.cos(a * 27 + q)) for q in (0, 1.7)]
            mood = "happy"
        if plan["stands"] and a > .7 and e <= 0:                  # he stares down at his dinner, and dribbles
            look, wide = [(0, .95)] * 2, .12 + .06 * math.sin(t * 5)
        if e > 0:
            dn = ease((e - LAND) / .2) if not plan["stands"] else 1
            look, mood = [(0, .95 * dn)] * 2, "calm"
            if e < BITE:
                wide = .10 + .25 * dn + .65 * ease((e - INHALE + .35) / .4)
            elif e < BURP:                                       # three chews, then a gulp
                c = e - BITE
                wide = .30 * abs(math.sin(c * 9.5)) * (c < .99)
                slide, closed, mood = int(16 * math.sin(c * 9.5) * (c < .99)), .45, "happy"
                look = [(.25 * math.sin(c * 19), .2)] * 2
            else:
                c = e - BURP
                wide = .62 * ease(c / .08) * (1 - ease((c - .38) / .14)) + .05
                closed, look = .75 * (1 - ease((c - .45) / .1)), [(0, 0)] * 2       # and then he looks at you
                mood, rumble = "smug", rumble + 14 * math.sin(c * 90) * (c < .4)
            if BITE - .01 <= e < BITE + .3:
                shake += 34 * math.exp(-(e - BITE) * 11) * math.sin(e * 85)
        pic = None
        if food is not None and (e > -.3 or plan["stands"]) and e < BITE:            # lands in the road, looks up, screams, gets sucked in
            pull = ease((e - INHALE) / (BITE - INHALE)) ** 1.5
            scream = e > (.42 if not plan["stands"] else INHALE - .1)
            talk = says(t)
            shape, m = ("D", 1.0) if scream else talk or ("X", 0)
            px = food.draw(shape, food.c["rest"], [(0, -.9)] * len(food.eyes), m, 0, "scared", .4 if scream else .3 * m)
            fk = min(W * .50 / food.w, H * .21 / food.h) * (1 - .50 * pull)
            if plan.get("secret"):                                # the telly hides who it is
                px = censor(px)
            y0 = H * .925 - max(0, LAND - e) / LAND * H * .75
            mouth = foot - (g.h * (1 - SPLIT) + g.gap * .38) * k
            y0 = H * .925 if plan["stands"] else y0
            y0 -= 26 * m * (not scream) + H * .06 * bool(plan.get("secret"))
            quake = (10 * math.sin(e * 88) if scream else 0) * (1 - pull)
            pic = (px, W / 2 + quake, y0 + (mouth + food.h * fk * .5 - y0) * pull, fk)
            if pull > .86:
                inside, pic = cv2.resize(px, None, fx=fk / k, fy=fk / k, interpolation=cv2.INTER_AREA), None
        z = 1.04 + (.05 * roll if not up else .06)
        frame = cv2.warpAffine(plate, np.float32([[z, 0, W / 2 - plate.shape[1] / 2 * z], [0, z, H / 2 - plate.shape[0] / 2 * z + rumble]]), (W, H), borderMode=cv2.BORDER_REFLECT)
        frame = cv2.convertScaleAbs(frame, alpha=.20 if not up else .60)
        x = W / 2 + shake
        spin = .5 + .5 * math.sin(t * 13), .5 - .5 * math.sin(t * 13)
        lamp = lambda q: (x + (q[0] - .5) * g.w * k, foot + rumble - (1 - q[1]) * g.h * k)
        up_y = (g.h * .05 + (g.gap - g.h * .05) * wide) * k
        spots = [(*lamp(q), (70 + 120 * roll) if not up else 150, (205, 235, 255)) for q in LAMPS]
        spots += [(lamp(q)[0], lamp(q)[1] - up_y, 210, tuple(v * b * (1 if up else .5) for v in (10, 110, 255))) for q, b in zip(BEACONS, spin)]
        shadow = np.zeros((H // 8, W // 8), np.float32)
        cv2.ellipse(shadow, (int(x / 8), int((foot - 8) / 8)), (int(g.w * k * .52 / 8), 9), 0, 0, 360, .85, -1)
        frame = (frame * (1 - cv2.resize(cv2.GaussianBlur(shadow, (0, 0), 3), (W, H))[..., None])).astype(np.uint8)
        place(frame, g.draw(wide, look, closed, mood, inside, slide), x, foot + rumble, k, .16 if not up else 1)
        frame = np.clip(frame + glow(None, spots) * (.9 if not up else .42), 0, 255).astype(np.uint8)
        if pic:
            place(frame, *pic)
        lip = foot - (g.h * (1 - SPLIT) + g.gap * .15) * k
        bits(frame, e - BITE, x, lip)
        if plan.get("secret"):                                   # right in his face, and closer still when he bites
            q = 1.10 + .10 * ease(e / BITE) + .26 * ease((e - BITE + .10) / .10)
            frame = cv2.warpAffine(frame, np.float32([[q, 0, W / 2 * (1 - q)], [0, q, (lip - H * .02) * (1 - q)]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        if plan.get("spits") and SPIT <= e < SPIT + 1.3:         # straight at the camera, splat, and it slides down the glass
            if "cushion" not in _bits:
                c = food.base[:int(food.h * .42), int(food.w * .155):int(food.w * .50)].copy()
                m = np.zeros(c.shape[:2], np.uint8); q = 26
                cv2.rectangle(m, (q, q), (c.shape[1] - q, c.shape[0] - q), 255, -1); m = cv2.GaussianBlur(cv2.dilate(m, np.ones((2 * q - 8, 2 * q - 8), np.uint8)), (0, 0), 2)
                c[..., 3] = np.minimum(c[..., 3], m); _bits["cushion"] = c
            c, a_ = _bits["cushion"], e - SPIT
            u = min(1.0, a_ / .30)
            size = (.12 + 1.65 * u ** 2.2) * (1 + .16 * math.exp(-(a_ - .30) * 14) * (a_ > .30))
            R = cv2.getRotationMatrix2D((c.shape[1] / 2, c.shape[0] / 2), 260 * (1 - u) - 9, size)
            slip = max(0, a_ - .55)
            R[:, 2] += [W * (.5 + .13 * u) - c.shape[1] / 2, lip + (H * .47 - lip) * u + 1500 * slip ** 2 - c.shape[0] / 2]
            pm = c.copy(); pm[..., :3] = (pm[..., :3].astype(np.uint16) * pm[..., 3:4] // 255).astype(np.uint8)
            sp = cv2.warpAffine(pm, R, (W, H))
            frame = np.clip(sp[..., :3].astype(np.uint16) + frame.astype(np.uint16) * (255 - sp[..., 3:4].astype(np.uint16)) // 255, 0, 255).astype(np.uint8)
        if e >= BURP:                                            # a green cloud
            c = e - BURP
            n = np.zeros((H // 8, W // 8), np.float32)
            r = random.Random(5)
            for _ in range(16):
                q, d = r.uniform(-1, 1), r.uniform(.2, 1)
                cv2.circle(n, (int((x + q * (260 + 500 * c)) / 8), int((lip + 300 * d * c - 260 * c * c) / 8)), int(7 + 26 * c * d), .5, -1)
            n = cv2.resize(cv2.GaussianBlur(n, (0, 0), 7), (W, H))[..., None] * max(0, 1 - c / .9)
            frame = np.clip(frame * (1 - n) + n * np.float32([70, 190, 150]), 0, 255).astype(np.uint8)
        dress(frame, i, t)
