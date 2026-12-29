"""The graphics that make it a TV show: freeze-frame posters, the live vote board and the "next time" strap."""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw
import bincam_overlay as B
from paint import over, to_bgra

W, H = 1080, 1920
POSTER_S = .52                                                   # how long a housemate stays frozen after their line


def bgr(colour):
    return np.float32([int(colour[k:k + 2], 16) for k in (5, 3, 1)])


def fit(text, size, room):
    while B.font(B.BLACK, size).getlength(text) > room:
        size -= 4
    return B.font(B.BLACK, size)


def cutout(img, width, colour=None):
    """A puppet with a thick white border, like a sticker. With a colour, only its shape shows."""
    k, pad = width / img.shape[1], 46
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    if colour is not None:
        im[..., :3] = colour
    edge = cv2.GaussianBlur(cv2.dilate(im[..., 3], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))), (0, 0), 1.5)
    out = np.full_like(im, 255)
    out[..., 3] = edge
    over(out, im, 0, 0)
    return out


def zoomed(img, z, dx=0.0, dy=0.0):
    return cv2.warpAffine(img, np.float32([[z, 0, W / 2 * (1 - z) + dx], [0, z, H / 2 * (1 - z) + dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)


class Poster:
    """The housemate line-up: a flash, a burst of their colour, a giant name and what they used to be."""
    def __init__(self, face, colour, name, fact, number, secret=False):
        c = bgr("#5B6B78" if secret else colour)
        yy, xx = np.mgrid[0:H:2, 0:W:2].astype(np.float32)
        a, d = np.arctan2(yy - H * .43, xx - W / 2), np.hypot(xx - W / 2, yy - H * .43)
        rays = .5 + .5 * np.tanh(np.sin(a * 11) * 9)
        dots = (np.hypot(xx % 36 - 18, yy % 36 - 18) < 15 * np.clip((yy / H - .45) * 1.5, 0, 1)) * 1.0
        k = (.62 + .30 * rays) * (1.12 - .42 * d / H) * (1 - .45 * dots)
        self.bg = cv2.resize(np.clip(k[..., None] * c, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        body = cutout(face, 790, (22, 16, 14) if secret else None)
        shade = np.zeros_like(body); shade[..., 3] = body[..., 3] // 2
        self.body = np.zeros((H, W, 4), np.uint8)
        x, y = (W - body.shape[1]) // 2, int(H * .45 - body.shape[0] / 2)
        over(self.body, shade, x + 26, y + 30); over(self.body, body, x, y)
        text = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(text)
        d.polygon([(0, 1296), (W, 1236), (W, 1584), (0, 1628)], fill=(14, 15, 14, 255))
        d.polygon([(0, 1296), (W, 1236), (W, 1254), (0, 1314)], fill="#FFE44D")
        d.text((W / 2, 1392), name, font=fit(name, 230, W - 120), fill="white", anchor="mm")
        d.text((W / 2, 1534), fact, font=fit(fact, 62, W - 110), fill="#FFE44D", anchor="mm")
        B.sticker(text, f"HOUSEMATE {number}", W / 2, 1196, 64, 3)
        if secret:
            d.text((W / 2, 840), "?", font=B.font(B.BLACK, 420), fill="white", anchor="mm")
        self.text = to_bgra(text)

    def __call__(self, t):
        pop = math.exp(-t * 20)
        img = zoomed(self.bg, 1.06 + .05 * t)
        over(img, zoomed(self.body, 1 + .30 * pop + .035 * t, 10 * math.sin(t * 70) * pop), 0, 0)
        over(img, zoomed(self.text, 1.0, -W * .9 * math.exp(-t * 26), -56), 0, 0)
        flash = max(0.0, 1 - t / .13)
        return cv2.addWeighted(img, 1 - flash, np.full_like(img, 255), flash, 0) if flash else img


def hops(start, end):
    """When the red frame jumps to the next face: fast at first, slower and slower, then it stays put."""
    out, t, step = [], start + .35, .10
    while t + step < end - .55:
        out.append(t); t += step; step *= 1.07
    return out


class Board:
    """Every housemate, a bar that nobody can read yet, and a red frame hunting for somebody."""
    TOP, ROW = 556, 138                                        # ends above the strip where the apps write the title and the name

    def __init__(self, people, title="WHO GETS BINNED?", sticker="YOU DECIDE"):
        few = len(people) <= 4                                    # a short clip asks about three or four of them, so each one gets a big row
        self.ROW = 868 // len(people) if few else min(self.ROW, 868 // len(people))      # a full house still has to end above the sticker
        u = 1.45 if few else (self.ROW - 16) / 122
        self.u = u
        self.FACE, self.PAD = (290, (self.ROW - 16 - 122 * u) / 2) if few else (190, 0)
        im = Image.new("RGB", (W, H), "#0D1210")
        d = ImageDraw.Draw(im)
        for y in range(0, H, 8):
            d.line([(0, y), (W, y)], fill="#121A16", width=3)
        d.rectangle([0, 0, W, 16], fill="#FF2A2A")
        d.text((W / 2, 292), title, font=fit(title, 130, W - 90), fill="white", anchor="mm")
        B.sticker(im := im.convert("RGBA"), sticker, W / 2, 1484, 84, -3)
        d = ImageDraw.Draw(im)
        for k, (name, colour, _) in enumerate(people):
            y, x = self.TOP + k * self.ROW, self.FACE + 20
            d.rounded_rectangle([50, y, W - 50, y + self.ROW - 16], 22, fill="#1C2722")
            d.rounded_rectangle([50, y, self.FACE, y + self.ROW - 16], 22, fill=tuple(int(int(colour[q:q + 2], 16) * .42) for q in (1, 3, 5)))
            if name is None:                                      # hidden: a black strip where the name should be
                d.rounded_rectangle([206, y + 9 * u, 560, y + 60 * u], 8, fill="black")
                d.text((222, y + 10 * u), "? ? ?", font=B.font(B.BLACK, int(48 * u)), fill="white")
                d.text((120, y + (self.ROW - 16) / 2), "" if people[k][2] is not None else "?", font=B.font(B.BLACK, 86), fill="white", anchor="mm")
            else:
                d.text((x, y + self.PAD + 12 * u), name, font=B.font(B.BLACK, int(50 * u)), fill=colour)
            d.rounded_rectangle([x, y + self.PAD + 78 * u, W - 250, y + self.PAD + 108 * u], 15, fill="#0D1210")
            d.text((W - (150 if few else 110), y + self.PAD + 61 * u), "??", font=B.font(B.BLACK, 66), fill="white", anchor="rm")
        self.bg = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        self.people = people
        for k, (_, _, face) in enumerate(people):
            if face is None:
                continue
            f = cv2.resize(face, None, fx=(u := min((self.ROW - 22) / face.shape[0], (self.FACE - 68) / face.shape[1])), fy=u, interpolation=cv2.INTER_AREA)
            over(self.bg, f, (50 + self.FACE) // 2 - f.shape[1] // 2, self.TOP + k * self.ROW + (self.ROW - 16) // 2 - f.shape[0] // 2)
        self.live = Image.new("RGBA", (420, 110), (0, 0, 0, 0))
        B.sticker(self.live, "LIVE VOTE", 210, 55, 52, 0, fg="white", bg="#E01E1E")
        self.live = to_bgra(self.live)

    def __call__(self, t, start, end):
        img, n, jumps = self.bg.copy(), len(self.people), hops(start, end)
        done = sum(a <= t for a in jumps)
        at = (n - 1 - (len(jumps) - done)) % n                    # always stops on the last face in the list
        for k, (_, colour, _) in enumerate(self.people):
            y = self.TOP + k * self.ROW
            u, x = self.u, self.FACE + 28
            v = .5 + .22 * math.sin(t * (5 + k) + k * 2) + .20 * math.sin(t * (11 - k) + k)
            cv2.rectangle(img, (x, int(y + self.PAD + 84 * u)), (x + int(v * (W - 262 - x)), int(y + self.PAD + 102 * u)), tuple(map(float, bgr(colour))), -1, cv2.LINE_AA)
        y, landed = self.TOP + at * self.ROW, done == len(jumps)
        if not landed or int(t * 9) % 2 == 0:
            cv2.rectangle(img, (46, y - 4), (W - 46, y + self.ROW - 12), (40, 40, 255), 12, cv2.LINE_AA)
        if landed:
            img[y:y + self.ROW - 16, 50:W - 50] = cv2.add(img[y:y + self.ROW - 16, 50:W - 50], (0, 0, 70, 0))
        if int(t * 2.5) % 2 == 0:
            over(img, self.live, W // 2 - 210, 140)
        age = t - start
        return zoomed(img, 1 + .5 * math.exp(-age * 18) + .012 * age)


_strap = {}


def next_time(img, age, again):
    """The trailer look: black bars, a harder grade, and a strap that says what this is."""
    if not _strap:
        im = Image.new("RGBA", (W, 260), (0, 0, 0, 0))
        B.sticker(im, "NEXT TIME", W / 2, 130, 118, -3, fg="white", bg="#E01E1E")
        _strap["n"] = to_bgra(im)
    img[:] = cv2.convertScaleAbs(img, alpha=1.18, beta=-16)
    img[H - 190:] = 0
    s = _strap["n"]
    k = 1 if again else 1 + .8 * math.exp(-age * 18)
    s = cv2.resize(s, None, fx=k, fy=k) if k > 1.01 else s
    over(img, s, (W - s.shape[1]) // 2, int(H * .775 - s.shape[0] / 2))
    flash = max(0.0, 1 - age / .10)
    if flash:
        img[:] = cv2.addWeighted(img, 1 - flash, np.full_like(img, 255), flash, 0)


def face_box(k, count):
    """Where face k of `count` sits in the grid below: x0, y0, x1, y1."""
    inrow = min(4, count - k // 4 * 4)
    x, y = (W - inrow * 232 - (inrow - 1) * 24) // 2 + k % 4 * 256, 6 + k // 4 * 316
    return x, y, x + 232, y + 290


def line_up(people, gone=()):
    """Everybody's face and name in a grid, for the last question. Returns a picture the width of the screen."""
    cols, tile, gap = 4, 232, 24
    rows = -(-len(people) // cols)
    im = Image.new("RGBA", (W, rows * 316 + 20), (0, 0, 0, 0))
    d, spots = ImageDraw.Draw(im), []
    for k, (name, colour, _) in enumerate(people):
        inrow = min(cols, len(people) - k // cols * cols)
        x = (W - inrow * tile - (inrow - 1) * gap) // 2 + k % cols * (tile + gap)
        y = 6 + k // cols * 316
        colour = '#8A8F8C' if name in gone else colour
        c = tuple(int(colour[q:q + 2], 16) for q in (1, 3, 5))
        d.rounded_rectangle([x - 6, y - 6, x + tile + 6, y + 296], 34, fill="black")
        d.rounded_rectangle([x, y, x + tile, y + 290], 28, fill=tuple(int(v * .50) for v in c))
        d.rounded_rectangle([x, y + 226, x + tile, y + 290], 28, fill=colour); d.rectangle([x, y + 226, x + tile, y + 256], fill=colour)
        d.text((x + tile / 2, y + 258), name, font=fit(name, 42, tile - 22), fill="#101010", anchor="mm")
        spots.append((x + tile // 2, y + 113))
    out = to_bgra(im)
    for (x, y), (name, _, face) in zip(spots, people):
        u = min(206 / face.shape[0], 204 / face.shape[1])
        f = cv2.resize(face, None, fx=u, fy=u, interpolation=cv2.INTER_AREA)
        out_ = name in gone
        if out_:                                                  # voted out: grey, with a red line through them
            f[..., :3] = f[..., :3].mean(2, keepdims=True).astype(np.uint8) // 2 + 30
        over(out, f, x - f.shape[1] // 2, y - f.shape[0] // 2)
        if out_:
            cv2.line(out, (x - 96, y + 92), (x + 96, y - 92), (30, 30, 235, 255), 16, cv2.LINE_AA)
    return out
