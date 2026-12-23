"""Build a vertical frame from a square background plate plus fixed cut-out puppets.

usage: python pipeline/composite.py BG OUT --put krispin@0.30,0.66,0.48,talk --put nana_peel@0.72,0.70,0.50,grin
Each --put is name@x,y,width,mouth: x,y = puppet centre and width as fractions of the 1080x1920 frame.
mouth: talk (open, 0-1 via --open), grin, smirk, flat, none.
"""
import argparse, json, math, os
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
CAST = json.load(open(os.path.join(os.path.dirname(__file__), "..", "cast", "cast.json")))


def cover(img):
    s = max(W / img.width, H / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    l, t = (img.width - W) // 2, (img.height - H) // 2
    return img.crop((l, t, l + W, t + H))


def marker_mouth(d, cx, cy, w, kind, openness=0.7):
    """Thick white marker strokes with a dark edge, like the drawn-on mouths."""
    lw = max(6, int(w * 0.09))
    def stroke(fn):
        fn(lw + 8, (20, 20, 20))
        fn(lw, (250, 250, 245))
    if kind == "talk":
        h = w * (0.18 + 0.5 * openness)
        box = [cx - w / 2, cy - h / 3, cx + w / 2, cy + h * 2 / 3]
        d.ellipse([box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4], fill=(20, 20, 20))
        d.chord(box, 0, 360, fill=(40, 10, 12), outline=(250, 250, 245), width=lw)
        tongue = [cx - w * 0.25, cy + h * 0.25, cx + w * 0.25, cy + h * 0.62]
        d.chord(tongue, 180, 360, fill=(200, 70, 80))
        d.rectangle([cx - w * 0.3, box[1] + lw * 0.8, cx + w * 0.3, box[1] + lw * 0.8 + h * 0.16], fill=(250, 250, 245))
    elif kind in ("grin", "smirk"):
        a0, a1 = (20, 160) if kind == "grin" else (10, 120)
        box = [cx - w / 2, cy - w / 2.6, cx + w / 2, cy + w / 2.6]
        stroke(lambda width, col: d.arc(box, a0, a1, fill=col, width=width))
    elif kind == "flat":
        stroke(lambda width, col: d.line([cx - w / 2, cy, cx + w / 2, cy], fill=col, width=width))


def place(frame, name, x, y, wfrac, mouth, openness):
    p = CAST[name]
    pup = Image.open(p["img"]).convert("RGBA")
    pw = int(W * wfrac)
    pup = pup.resize((pw, int(pup.height * pw / pup.width)), Image.LANCZOS)
    left, top = int(x * W - pup.width / 2), int(y * H - pup.height / 2)
    # soft contact shadow so the puppet sits in the bin
    sh = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([left + pup.width * 0.1, top + pup.height * 0.88, left + pup.width * 0.9,
                                top + pup.height * 1.04], fill=(0, 0, 0, 170))
    frame.alpha_composite(sh.filter(ImageFilter.GaussianBlur(18)))
    frame.alpha_composite(pup, (left, top))
    if mouth != "none":
        mx, my, mw = p["mouth"]
        marker_mouth(ImageDraw.Draw(frame), left + mx * pup.width, top + my * pup.height, mw * pup.width, mouth, openness)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bg")
    ap.add_argument("out")
    ap.add_argument("--put", action="append", default=[])
    ap.add_argument("--open", type=float, default=0.7)
    a = ap.parse_args()
    frame = cover(Image.open(a.bg).convert("RGB")).convert("RGBA")
    for spec in a.put:
        name, rest = spec.split("@")
        x, y, w, mouth = rest.split(",")
        place(frame, name, float(x), float(y), float(w), mouth, a.open)
    frame.convert("RGB").save(a.out, quality=93)


if __name__ == "__main__":
    main()


INK, WHITE, MOUTH, TONGUE = (20, 20, 20), (250, 250, 245), (40, 10, 12), (200, 70, 80)


def viseme_mouth(d, cx, cy, w, shape, rest="smirk"):
    """Marker-style mouth for one Rhubarb Lip Sync shape (A-H, X = rest)."""
    lw = max(6, int(w * 0.09))

    def hole(ww, hh, teeth_top=0.0, teeth_bot=0.0, tongue=0.0, tongue_up=False):
        lw = max(4, int(min(ww, hh * 1.6) * 0.1))
        box = [cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2]
        d.ellipse([box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4], fill=INK)
        d.ellipse(box, fill=MOUTH)
        if tongue:
            ty = cy - hh * 0.1 if tongue_up else cy + hh * 0.05
            d.chord([cx - ww * 0.28, ty, cx + ww * 0.28, ty + hh * tongue], 180, 360, fill=TONGUE)
        if teeth_top:
            d.rectangle([cx - ww * 0.32, box[1] + lw * 0.6, cx + ww * 0.32, box[1] + lw * 0.6 + hh * teeth_top], fill=WHITE)
        if teeth_bot:
            d.rectangle([cx - ww * 0.28, box[3] - lw * 0.6 - hh * teeth_bot, cx + ww * 0.28, box[3] - lw * 0.6], fill=WHITE)
        d.ellipse(box, outline=WHITE, width=lw)

    if shape == "X":
        marker_mouth(d, cx, cy, w, rest)
    elif shape == "A":   # M B P: lips pressed
        marker_mouth(d, cx, cy, w * 0.8, "flat")
    elif shape == "B":   # most consonants: teeth slightly apart
        hole(w * 0.85, w * 0.36, teeth_top=0.22, teeth_bot=0.16)
    elif shape == "C":   # EH, AE
        hole(w * 0.9, w * 0.45, teeth_top=0.18, tongue=0.4)
    elif shape == "D":   # AA: wide open
        hole(w, w * 0.7, teeth_top=0.14, tongue=0.45)
    elif shape == "E":   # AO, ER: rounded
        hole(w * 0.62, w * 0.55, tongue=0.3)
    elif shape == "F":   # UW, OW, W: puckered
        hole(w * 0.34, w * 0.34)
    elif shape == "G":   # F, V: top teeth on lip
        hole(w * 0.8, w * 0.32, teeth_top=0.38)
    elif shape == "H":   # L: tongue up behind teeth
        hole(w * 0.85, w * 0.5, teeth_top=0.15, tongue=0.45, tongue_up=True)
    else:
        marker_mouth(d, cx, cy, w, rest)
