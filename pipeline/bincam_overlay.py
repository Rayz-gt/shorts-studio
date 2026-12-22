"""Bin Cam look: turn a raw render into a cursed reality-TV security-cam frame.

usage: python bincam_overlay.py in.png out.jpg [--caption "TEXT"] [--speaker NAME]
       [--tags "KRISPIN@0.27,0.70" "NANA PEEL@0.72,0.74"] [--day 1] [--time 23:47:12]
"""
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf"


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)


def fisheye(img, k=0.10):
    a = np.asarray(img)
    h, w = a.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
    r2 = nx * nx + ny * ny
    f = (1 + k * r2) / (1 + 2 * k)
    sx = np.clip((nx * f) * (w / 2) + w / 2, 0, w - 1).astype(np.int32)
    sy = np.clip((ny * f) * (h / 2) + h / 2, 0, h - 1).astype(np.int32)
    return Image.fromarray(a[sy, sx])


def grade(img, keep=0.38, seed=3):
    a = np.asarray(img).astype(np.int16)
    lum = (a[..., 0] * 3 + a[..., 1] * 6 + a[..., 2]) // 10
    lum = np.clip((lum - 18) * 1.25, 0, 255)
    green = np.stack([lum * 0.55, lum * 1.0, lum * 0.45], -1)
    out = green * (1 - keep) + a * keep
    rng = np.random.default_rng(seed)
    out += rng.normal(0, 11, out.shape[:2])[..., None]
    out[::4] *= 0.90  # faint scanlines
    h, w = out.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    v = 1 - 0.55 * (((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / 2
    out *= v[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def outlined(d, xy, text, f, fill, stroke, sw, anchor="la"):
    d.text(xy, text, font=f, fill=fill, stroke_width=sw, stroke_fill=stroke, anchor=anchor)


def sticker(base, text, cx, cy, size, tilt, fg="#111111", bg="#FFE44D"):
    f = font(BLACK, size)
    l, t, r, b = f.getbbox(text)
    pad = size // 3
    tile = Image.new("RGBA", (r - l + pad * 2 + 16, b - t + pad * 2 + 16), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle([8, 8, tile.width - 8, tile.height - 8], radius=size // 3,
                        fill=bg, outline="white", width=8)
    d.text((8 + pad - l, 8 + pad - t), text, font=f, fill=fg)
    tile = tile.rotate(tilt, resample=Image.BICUBIC, expand=True)
    base.alpha_composite(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--caption", default="")
    ap.add_argument("--speaker", default="")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--day", type=int, default=1)
    ap.add_argument("--time", default="23:47:12")
    ap.add_argument("--cam", default="BIN CAM 02")
    a = ap.parse_args()

    img = Image.open(a.src).convert("RGB")
    s = max(W / img.width, H / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    img = img.crop(((img.width - W) // 2, (img.height - H) // 2,
                    (img.width - W) // 2 + W, (img.height - H) // 2 + H))
    img = grade(fisheye(img)).filter(ImageFilter.UnsharpMask(2, 60, 2))
    base = img.convert("RGBA")
    d = ImageDraw.Draw(base)

    # camera chrome
    mono = font(MONO, 44)
    d.ellipse([60, 92, 100, 132], fill="#FF2A2A")
    outlined(d, (118, 88), "REC", mono, "white", "black", 3)
    outlined(d, (W - 60, 88), a.cam, mono, "white", "black", 3, anchor="ra")
    outlined(d, (60, H - 120), f"DAY {a.day:02d}", mono, "white", "black", 3)
    outlined(d, (W - 60, H - 120), a.time, mono, "white", "black", 3, anchor="ra")
    for (x0, y0, dx, dy) in [(40, 60, 1, 1), (W - 40, 60, -1, 1), (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)]:
        d.line([(x0, y0), (x0 + 90 * dx, y0)], fill="white", width=6)
        d.line([(x0, y0), (x0, y0 + 90 * dy)], fill="white", width=6)

    # show bug
    sticker(base, "BIN NIGHT", W / 2, 200, 46, 3, fg="white", bg="#1DB954")

    for t in a.tags:
        name, pos = t.rsplit("@", 1)
        x, y = (float(v) for v in pos.split(","))
        sticker(base, name, x * W, y * H, 44, -4 if x < 0.5 else 5)

    if a.caption:
        f = font(BLACK, 82)
        words, lines, cur = a.caption.split(), [], ""
        for w_ in words:
            test = (cur + " " + w_).strip()
            if f.getlength(test) > W - 160 and cur:
                lines.append(cur)
                cur = w_
            else:
                cur = test
        lines.append(cur)
        y = int(H * 0.36)
        if a.speaker:
            outlined(d, (W / 2, y - 70), a.speaker, font(BLACK, 46), "#FFE44D", "black", 6, anchor="mm")
        for ln in lines:
            outlined(d, (W / 2, y), ln, f, "white", "black", 10, anchor="mt")
            y += 96

    base.convert("RGB").save(a.dst, quality=92)


if __name__ == "__main__":
    main()
