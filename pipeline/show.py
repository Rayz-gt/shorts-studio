"""The graphics that make it a TV show: freeze-frame posters, the live vote board, Gary's jaws and the "next time" strap."""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw
import bincam_overlay as B
from paint import over, to_bgra

W, H = 1080, 1920
POSTER_S = .62                                                   # how long a housemate stays frozen after their line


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
        over(img, zoomed(self.text, 1.0, -W * .9 * math.exp(-t * 26)), 0, 0)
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
    TOP, ROW = 705, 138

    def __init__(self, people, title="WHO GETS BINNED?", sticker="YOU DECIDE"):
        if len(people) > 7:                                       # a full house still has to end above the sticker
            self.TOP, self.ROW = 720, 968 // len(people)
        im = Image.new("RGB", (W, H), "#0D1210")
        d = ImageDraw.Draw(im)
        for y in range(0, H, 8):
            d.line([(0, y), (W, y)], fill="#121A16", width=3)
        d.rectangle([0, 0, W, 16], fill="#FF2A2A")
        d.text((W / 2, 330), title, font=fit(title, 130, W - 90), fill="white", anchor="mm")
        B.sticker(im := im.convert("RGBA"), sticker, W / 2, 1760, 92, -3)
        d = ImageDraw.Draw(im)
        for k, (name, colour, _) in enumerate(people):
            y = self.TOP + k * self.ROW
            d.rounded_rectangle([50, y, W - 50, y + self.ROW - 16], 22, fill="#1C2722")
            d.text((210, y + 14), name, font=B.font(B.BLACK, 50), fill=colour)
            d.rounded_rectangle([210, y + 78, W - 210, y + 108], 15, fill="#0D1210")
            d.text((W - 80, y + 64), "??", font=B.font(B.BLACK, 66), fill="white", anchor="rm")
        self.bg = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        self.people = people
        for k, (_, _, face) in enumerate(people):
            f = cv2.resize(face, None, fx=(u := min(112 / face.shape[0], 118 / face.shape[1])), fy=u, interpolation=cv2.INTER_AREA)
            over(self.bg, f, 126 - f.shape[1] // 2, self.TOP + k * self.ROW + 64 - f.shape[0] // 2)
        self.live = Image.new("RGBA", (420, 110), (0, 0, 0, 0))
        B.sticker(self.live, "LIVE VOTE", 210, 55, 52, 0, fg="white", bg="#E01E1E")
        self.live = to_bgra(self.live)

    def __call__(self, t, start, end):
        img, n, jumps = self.bg.copy(), len(self.people), hops(start, end)
        done = sum(a <= t for a in jumps)
        at = (n - 1 - (len(jumps) - done)) % n                    # always stops on the last face in the list
        for k, (_, colour, _) in enumerate(self.people):
            y = self.TOP + k * self.ROW
            v = .5 + .22 * math.sin(t * (5 + k) + k * 2) + .20 * math.sin(t * (11 - k) + k)
            cv2.rectangle(img, (218, y + 84), (218 + int(v * (W - 440)), y + 102), tuple(map(float, bgr(colour))), -1, cv2.LINE_AA)
        y, landed = self.TOP + at * self.ROW, done == len(jumps)
        if not landed or int(t * 9) % 2 == 0:
            cv2.rectangle(img, (46, y - 4), (W - 46, y + self.ROW - 12), (40, 40, 255), 12, cv2.LINE_AA)
        if landed:
            img[y:y + self.ROW - 16, 50:W - 50] = cv2.add(img[y:y + self.ROW - 16, 50:W - 50], (0, 0, 70, 0))
        if int(t * 2.5) % 2 == 0:
            over(img, self.live, W // 2 - 210, 140)
        age = t - start
        return zoomed(img, 1 + .5 * math.exp(-age * 18) + .012 * age)


_jaw = {}


def jaw():
    """The bottom half of the crusher; the top half is this one upside down."""
    if "j" not in _jaw:
        h, deep = H // 2 + 150, 190
        im = Image.new("RGBA", (W, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for k in range(-1, 5):
            x = k * W / 4
            d.polygon([(x, deep + 4), (x + W / 8, 0), (x + W / 4, deep + 4)], fill="#AEB7B4")
            d.polygon([(x + W / 8, 0), (x + W / 4, deep + 4), (x + W / 8, deep + 4)], fill="#6D7774")
        d.rectangle([0, deep, W, h], fill="#39423F")
        for x in range(-120, W, 160):
            d.polygon([(x, deep + 130), (x + 80, deep + 130), (x + 190, deep + 20), (x + 110, deep + 20)], fill="#FFC21A")
        d.line([(0, deep + 16), (W, deep + 16)], fill="#111", width=10); d.line([(0, deep + 134), (W, deep + 134)], fill="#111", width=10)
        for x in range(70, W, 235):
            for y in range(deep + 230, h, 210):
                d.ellipse([x - 24, y - 24, x + 24, y + 24], fill="#202624"); d.ellipse([x - 18, y - 20, x + 14, y + 12], fill="#5C6764")
        a = np.asarray(im).astype(np.float32)
        a[..., :3] *= np.linspace(1.15, .45, h)[:, None, None]
        rust = cv2.resize(np.random.default_rng(4).normal(1, .13, (h // 24, W // 24)).astype(np.float32), (W, h), interpolation=cv2.INTER_CUBIC)
        a[..., :3] *= rust[..., None]
        _jaw["j"] = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
        _jaw["t"] = np.roll(_jaw["j"][::-1], W // 8, 1)
    return _jaw["t"], _jaw["j"]


def jaws(img, t, bite, shut):
    """Gary: the jaws snap once when he is named, open again, and then close on the camera."""
    if t < bite:
        return
    a, b = t - bite, shut - t
    if b < .16:
        gap = max(0.0, b / .16) ** 2 * .74
    elif a < .12:
        gap = 1 - .72 * (a / .12) ** 2
    else:
        gap = .28 + .46 * (1 - math.exp(-(a - .12) * 6))
    top, bottom = jaw()
    g, sh = int(gap * H / 2), int(14 * math.sin(t * 80) * max(math.exp(-abs(a - .12) * 9), math.exp(-abs(b) * 9)))
    red = .25 + .2 * math.sin(t * 16)
    img[:] = cv2.addWeighted(img, 1 - red * .5, np.full_like(img, (0, 0, 200)), red * .5, 0)
    over(img, top, sh, H // 2 + 95 - g - top.shape[0])
    over(img, bottom, -sh, H // 2 - 95 + g)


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
    over(img, s, (W - s.shape[1]) // 2, int(H * .80 - s.shape[0] / 2))
    flash = max(0.0, 1 - age / .10)
    if flash:
        img[:] = cv2.addWeighted(img, 1 - flash, np.full_like(img, 255), flash, 0)
