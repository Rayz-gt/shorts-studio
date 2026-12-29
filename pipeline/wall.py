"""The inside wall of the bin, with names scratched into the plastic by someone small. Lit by one moving torch.

The wall is a height map (ribs, moulding grain, dents, grooves), so the scratches catch the light as the torch moves.
"""
import math, random
import cv2
import numpy as np

# Letters as strokes on a 0-1 grid, y down. Capitals, the way a six-year-old writes them.
GLYPH = {
    "A": [[(0, 1), (.5, 0), (1, 1)], [(.2, .62), (.82, .60)]], "B": [[(0, 0), (0, 1)], [(0, 0), (.75, .1), (.7, .42), (0, .48), (.88, .62), (.8, .95), (0, 1)]],
    "D": [[(0, 0), (0, 1)], [(0, 0), (.7, .15), (.95, .5), (.7, .88), (0, 1)]], "E": [[(.85, 0), (0, 0), (0, 1), (.9, 1)], [(0, .48), (.7, .46)]],
    "G": [[(.9, .15), (.5, 0), (.08, .3), (.08, .75), (.5, 1), (.92, .8), (.92, .55), (.55, .55)]], "I": [[(.5, 0), (.5, 1)]],
    "K": [[(0, 0), (0, 1)], [(.85, 0), (.02, .55), (.9, 1)]], "L": [[(0, 0), (0, 1), (.85, .98)]],
    "M": [[(0, 1), (.1, 0), (.5, .6), (.9, 0), (1, 1)]], "N": [[(0, 1), (0, 0), (.85, 1), (.88, 0)]],
    "O": [[(.5, 0), (.08, .25), (.05, .7), (.5, 1), (.92, .72), (.92, .28), (.48, 0)]], "P": [[(0, 0), (0, 1)], [(0, .02), (.8, .1), (.8, .42), (0, .52)]],
    "R": [[(0, 0), (0, 1)], [(0, .02), (.8, .1), (.78, .42), (0, .5), (.88, 1)]], "S": [[(.88, .12), (.45, 0), (.08, .22), (.45, .48), (.9, .72), (.5, 1), (.05, .88)]],
    "T": [[(0, .02), (1, 0)], [(.5, 0), (.48, 1)]], "U": [[(0, 0), (.05, .8), (.45, 1), (.85, .8), (.9, 0)]],
    "W": [[(0, 0), (.25, 1), (.5, .4), (.75, 1), (1, 0)]], "Y": [[(0, 0), (.5, .5)], [(1, 0), (.4, 1)]]}

# name, centre x, centre y, letter height (all in frame heights/widths), tilt in degrees
LAYOUT = {
    "one": [("KRISPIN", .50, .50, .098, -4)],
    "hook": [("KRISPIN", .50, .30, .098, -4)],              # room underneath for the boy himself
    "two": [("NANA PEEL", .47, .135, .050, 3), ("KRISPIN", .47, .28, .070, -3), ("BUTTON", .50, .60, .090, 3)],
    "all": [("NANA PEEL", .40, .212, .046, 3), ("KRISPIN", .57, .295, .054, -4), ("DENT", .30, .385, .054, 5), ("MARGO", .70, .415, .050, -3),   # clear of the captions along the top
            ("SKYE", .32, .495, .052, -5), ("TALLY", .72, .535, .050, 4), ("WATTS", .34, .612, .052, 2), ("BUTTON", .62, .692, .056, -3), ("?", .52, .835, .075, -2)]}


def strokes(name, cx, cy, h, tilt, W, H, rng):
    """Every stroke of a word as pixel polylines, wobbly and uneven, each gone over two or three times."""
    lh, lw, gap = h * H, h * H * .56, h * H * .22
    if name == "?":                                          # a name somebody has scratched out until it can't be read
        out = strokes("SAM", cx, cy, h, tilt, W, H, rng)
        for _ in range(26):
            y = cy * H + rng.uniform(-.62, .62) * lh
            out.append(np.float32([[cx * W + (k / 6 - .5) * lh * 2.9 + rng.uniform(-14, 14), y + (rng.uniform(-.3, .3) + (k % 2 - .5) * .35) * lh] for k in range(7)]))
        return out
    wide = [lw * (.12 if c == "I" else .55 if c == " " else 1) for c in name]
    x, total, out = 0, sum(wide) + gap * (len(name) - 1), []
    ca, sa = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    for c, w in zip(name, wide):
        dy, s, lean = rng.uniform(-.09, .09) * lh, rng.uniform(.88, 1.12), rng.uniform(-.10, .10)
        for st in GLYPH.get(c, []):
            for rep in range(rng.choice((2, 3, 3))):
                pts = []
                for (ax, ay), (bx, by) in zip(st, st[1:]):
                    for k in range(6):
                        q = k / 6
                        pts.append((ax + (bx - ax) * q, ay + (by - ay) * q))
                pts.append(st[-1])
                j = (rng.uniform(-.035, .035), rng.uniform(-.03, .03))
                p = []
                for px, py in pts:
                    X = x + (.5 if c == "I" else px) * w - total / 2 + (lean * (.5 - py) + j[0] + rng.uniform(-.014, .014)) * lh
                    Y = (py - .5 + j[1] + rng.uniform(-.014, .014)) * lh * s + dy
                    p.append((cx * W + X * ca - Y * sa, cy * H + X * sa + Y * ca))
                out.append(np.float32(p))
        x += w + gap
    return out


class Wall:
    def __init__(self, layout, W, H):
        self.W, self.H, rng, r = W, H, random.Random(len(layout) * 7 + 3), np.random.default_rng(5)
        noise = lambda k, a: cv2.resize(r.normal(size=(H // k + 2, W // k + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * a
        x = np.linspace(0, 1, W, dtype=np.float32)[None]
        z = 9 * np.tanh(6 * np.cos(2 * np.pi * (x * 1.5 + .25))) + noise(260, 9) + noise(60, 1.2) + noise(5, .42) + noise(2, .30)
        groove, burr = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        self.up = (lambda y: .205 + (y - .212) * .865) if layout == "all" else (lambda y: y)       # the whole list ends above the strip the apps write on
        for name, cx, cy, h, tilt in LAYOUT[layout]:
            cy, h = self.up(cy), h * (.93 if layout == "all" else 1)
            th = max(3, int(h * H * .062))
            for p in strokes(name, cx, cy, h, tilt, W, H, rng):
                m = np.zeros((H, W), np.uint8)
                cv2.polylines(m, [np.int32(p * 8)], False, 255, max(2, int(th * rng.uniform(.55, 1.1))), cv2.LINE_AA, 3)
                groove = np.maximum(groove, m.astype(np.float32) / 255 * rng.uniform(.6, 1))
        for _ in range(70):                                  # years of ordinary scuffs
            a, b, c = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(-1, 1)
            n = rng.uniform(30, 190)
            m = np.zeros((H, W), np.uint8)
            cv2.line(m, (int(a), int(b)), (int(a + n * math.cos(c)), int(b + n * math.sin(c))), 255, 1, cv2.LINE_AA)
            z -= m.astype(np.float32) / 255 * .9
        burr = cv2.GaussianBlur(groove, (0, 0), 3.2) - groove * .8
        z += -cv2.GaussianBlur(groove, (0, 0), 1.0) * 7.5 + np.clip(burr, 0, 1) * 5
        self.gx, self.gy = cv2.Sobel(z, cv2.CV_32F, 1, 0, scale=.25), cv2.Sobel(z, cv2.CV_32F, 0, 1, scale=.25)
        self.inv = 1 / np.sqrt(self.gx ** 2 + self.gy ** 2 + 1)
        dirt = np.clip(noise(150, .20) + noise(30, .07) + .92, .45, 1.15)
        g = groove[..., None]
        plastic = np.float32([44, 74, 36]) * dirt[..., None]
        self.colour = (plastic * (1 - g) + np.float32([185, 222, 205]) * g).astype(np.float32)      # raw plastic shows pale in the cuts
        self.gy_, self.gx_ = np.mgrid[0:H, 0:W].astype(np.float32)

    def __call__(self, x, y, power=1.0):
        """The wall with the torch beam centred on x, y (frame units), held low and to the left."""
        px, py = x * self.W, self.up(y) * self.H
        lx, ly = px - 260 - self.gx_, py + 300 - self.gy_
        lz = 420.0
        n = 1 / np.sqrt(lx * lx + ly * ly + lz * lz)
        d = np.maximum(0, (-self.gx * lx - self.gy * ly + lz) * n * self.inv)
        hz = (lz * n + 1) * .5
        spec = np.maximum(0, (-self.gx * lx * n - self.gy * ly * n) * .5 + hz) * self.inv
        spec = spec ** 40
        r = np.sqrt(((self.gx_ - px) / 1.0) ** 2 + ((self.gy_ - py) * .92) ** 2) / (self.W * .60)
        spot = 1 / (1 + np.exp((r - .80) * 11)) * (1.12 - .42 * np.minimum(r, 1)) + .05 + .04 * np.exp(-r)
        spot = (spot * power).astype(np.float32)
        out = self.colour * (d * 2.5 * spot)[..., None] * np.float32([.80, .98, 1.10])
        out += (spec * spot * 60)[..., None] * np.float32([.75, .95, 1.0])
        return np.clip(out, 0, 255).astype(np.uint8)


def torch(path, t):
    """Where the hand points the torch at time t: eased between the points, never quite still."""
    a, b = path[0], path[-1]
    for p, q in zip(path, path[1:]):
        if p[0] <= t <= q[0]:
            a, b = p, q
            break
    k = 0 if b[0] <= a[0] else min(1, max(0, (t - a[0]) / (b[0] - a[0])))
    k = k * k * (3 - 2 * k)
    s = lambda f, p: math.sin(t * f + p)
    return a[1] + (b[1] - a[1]) * k + .010 * s(7.3, 1) + .008 * s(12.1, 0), a[2] + (b[2] - a[2]) * k + .006 * s(8.7, 2) + .004 * s(15.3, 4)
