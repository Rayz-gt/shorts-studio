"""Animate a Bin Cam shot: fixed cut-out puppets on a plate, moved by code and driven by the voice.

usage: python pipeline/animate.py SHOT.json OUT.mp4
SHOT: {"bg": "cast/bg_bin.jpg", "audio": "voice.wav", "seconds": 8, "caption": "...", "speaker_label": "KRISPIN",
       "puppets": [{"name": "krispin", "x": 0.30, "y": 0.64, "w": 0.50, "speaks": true, "rest": "smirk"}, ...]}
Motion: breathing squash/stretch, slow sway from the base, a head bob on loud syllables,
mouth openness from the voice loudness (smoothed), camera push-in and a little handheld drift.
"""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import composite as C
import bincam_overlay as B

W, H, FPS = 1080, 1920, 30


def load_audio(path, sr=16000):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768, sr


def mouth_track(audio, sr, n):
    hop = sr // FPS
    rms = np.array([np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2) + 1e-9) for i in range(n)])
    ref = np.percentile(rms[rms > 0], 95) if (rms > 0).any() else 1
    lv = np.clip((rms / ref - 0.12) / 0.88, 0, 1)
    out, cur = np.zeros(n), 0.0
    for i, v in enumerate(lv):          # fast open, slower close, like a real jaw
        cur += (v - cur) * (0.65 if v > cur else 0.35)
        out[i] = cur
    return out


def wobble(t, seed, freqs=(0.31, 0.53, 0.97), amps=(1.0, 0.5, 0.25)):
    return sum(a * math.sin(2 * math.pi * f * t + seed * (k + 1.7)) for k, (f, a) in enumerate(zip(freqs, amps)))


class Cam:
    """Bin Cam finish with the slow parts precomputed (fisheye map, vignette, chrome)."""
    def __init__(self, caption, speaker, tags, day=1):
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        nx, ny = (x - W / 2) / (W / 2), (y - H / 2) / (H / 2)
        f = (1 + 0.10 * (nx * nx + ny * ny)) / 1.2
        self.sx = np.clip(nx * f * W / 2 + W / 2, 0, W - 1).astype(np.int32)
        self.sy = np.clip(ny * f * H / 2 + H / 2, 0, H - 1).astype(np.int32)
        v = 1 - 0.55 * ((nx ** 2 + ny ** 2) / 2)
        v[::4] *= 0.90
        self.v = v[..., None].astype(np.float32)
        rng = np.random.default_rng(3)
        self.noise = [rng.normal(0, 11, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
        self.day, self.caption, self.speaker, self.tags = day, caption, speaker, tags
        self.chrome = None

    def finish(self, frame, i):
        a = np.asarray(frame)[self.sy, self.sx].astype(np.float32)
        lum = np.clip(((a[..., 0] * 3 + a[..., 1] * 6 + a[..., 2]) / 10 - 18) * 1.25, 0, 255)
        out = np.stack([lum * 0.55, lum, lum * 0.45], -1) * 0.62 + a * 0.38
        nz = self.noise[i % 6].repeat(2, 0).repeat(2, 1)
        out = (out + nz[..., None]) * self.v
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).convert("RGBA")
        img.alpha_composite(self.chrome_layer())
        d = ImageDraw.Draw(img)
        if (i // 15) % 2 == 0:                       # blinking REC dot
            d.ellipse([60, 92, 100, 132], fill="#FF2A2A")
        s = 23 * 3600 + 47 * 60 + 12 + i // FPS
        B.outlined(d, (W - 60, H - 120), f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}",
                   B.font(B.MONO, 44), "white", "black", 3, anchor="ra")
        return img.convert("RGB")

    def chrome_layer(self):
        if self.chrome is None:
            base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(base)
            mono = B.font(B.MONO, 44)
            B.outlined(d, (118, 88), "REC", mono, "white", "black", 3)
            B.outlined(d, (W - 60, 88), "BIN CAM 02", mono, "white", "black", 3, anchor="ra")
            B.outlined(d, (60, H - 120), f"DAY {self.day:02d}", mono, "white", "black", 3)
            for (x0, y0, dx, dy) in [(40, 60, 1, 1), (W - 40, 60, -1, 1), (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)]:
                d.line([(x0, y0), (x0 + 90 * dx, y0)], fill="white", width=6)
                d.line([(x0, y0), (x0, y0 + 90 * dy)], fill="white", width=6)
            B.sticker(base, "BIN NIGHT", W / 2, 200, 46, 3, fg="white", bg="#1DB954")
            for name, x, y in self.tags:
                B.sticker(base, name, x * W, y * H, 44, -4 if x < 0.5 else 5)
            if self.caption:
                f = B.font(B.BLACK, 82)
                words, lines, cur = self.caption.split(), [], ""
                for w_ in words:
                    t = (cur + " " + w_).strip()
                    if f.getlength(t) > W - 160 and cur:
                        lines.append(cur); cur = w_
                    else:
                        cur = t
                lines.append(cur)
                y = int(H * 0.30)
                if self.speaker:
                    B.outlined(d, (W / 2, y - 70), self.speaker, B.font(B.BLACK, 46), "#FFE44D", "black", 6, anchor="mm")
                for ln in lines:
                    B.outlined(d, (W / 2, y), ln, f, "white", "black", 10, anchor="mt"); y += 96
            self.chrome = base
        return self.chrome


def viseme_at(cues, t):
    for c in cues:
        if c["start"] <= t < c["end"]:
            return c["value"]
    return "X"


def puppet_frame(p, base, t, m, seed, cues=None):
    """Return the moved puppet image and its paste position."""
    pw = int(W * p["w"])
    breathe = 0.012 * math.sin(2 * math.pi * 0.42 * t + seed)
    sy = 1 + breathe + 0.05 * m                     # stretch up when the mouth opens
    sx = 1 - breathe * 0.6 - 0.025 * m              # keep volume: thinner as it stretches
    img = base.resize((max(1, int(pw * sx)), max(1, int(base.height * pw / base.width * sy))), Image.BICUBIC)
    if p.get("speaks") or p.get("rest", "none") != "none":
        mx, my, mw = C.CAST[p["name"]]["mouth"]
        if p.get("speaks") and cues is not None:
            C.viseme_mouth(ImageDraw.Draw(img), mx * img.width, my * img.height, mw * img.width,
                           viseme_at(cues, t), p.get("rest", "smirk"))
        else:
            kind = "talk" if (p.get("speaks") and m > 0.06) else p.get("rest", "smirk")
            C.marker_mouth(ImageDraw.Draw(img), mx * img.width, my * img.height, mw * img.width, kind, m)
    ang = 1.6 * wobble(t, seed) + (3.0 * m * math.sin(2 * math.pi * 1.3 * t) if p.get("speaks") else 0)
    pad = Image.new("RGBA", (img.width * 2, img.height * 2), (0, 0, 0, 0))
    pad.alpha_composite(img, (img.width // 2, img.height - img.height // 8))   # pivot near the base
    rot = pad.rotate(ang, resample=Image.BICUBIC, center=(pad.width / 2, img.height * 2 - img.height // 8))
    bob = -18 * m - 4 * wobble(t * 1.4, seed + 3)
    cx, base_y = p["x"] * W + 6 * wobble(t * 0.7, seed + 9), p["y"] * H + base.height * pw / base.width / 2
    return rot, (int(cx - rot.width / 2), int(base_y + bob - (img.height * 2 - img.height // 8)))


def main():
    shot = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    n = int(shot["seconds"] * FPS)
    audio, sr = load_audio(shot["audio"]) if shot.get("audio") else (np.zeros(16000 * 60, np.float32), 16000)
    mouth = mouth_track(audio, sr, n)
    cues = json.load(open(shot["visemes"]))["mouthCues"] if shot.get("visemes") else None
    plate = C.cover(Image.open(shot["bg"]).convert("RGB"))
    big = plate.resize((int(W * 1.12), int(H * 1.12)), Image.BICUBIC)
    bases = {p["name"]: Image.open(C.CAST[p["name"]]["img"]).convert("RGBA") for p in shot["puppets"]}
    shadow = {}
    cam = Cam(shot.get("caption", ""), shot.get("speaker_label", ""),
              [(p["label"], p["lx"], p["ly"]) for p in shot["puppets"] if p.get("label")])
    os.makedirs("/tmp/anim_frames", exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-"] + (["-i", shot["audio"]] if shot.get("audio") else []) +
                           ["-t", str(shot["seconds"]), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", out], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        z = 1 + 0.06 * t / shot["seconds"]                                   # slow push-in
        jx, jy = 5 * wobble(t * 0.8, 1), 4 * wobble(t * 0.9, 2)             # handheld drift
        cw, ch = int(big.width / 1.12 / z * 1.0), int(big.height / 1.12 / z)
        l = int((big.width - cw) / 2 + jx); tp = int((big.height - ch) / 2 + jy)
        frame = big.crop((l, tp, l + cw, tp + ch)).resize((W, H), Image.BILINEAR).convert("RGBA")
        for k, p in enumerate(shot["puppets"]):
            m = mouth[i] if p.get("speaks") else 0.0
            img, pos = puppet_frame(p, bases[p["name"]], t, m, seed=k * 2.3 + 1, cues=cues)
            if p["name"] not in shadow:
                s = Image.new("RGBA", (int(W * p["w"] * 1.1), 90), (0, 0, 0, 0))
                ImageDraw.Draw(s).ellipse([0, 20, s.width, 80], fill=(0, 0, 0, 170))
                shadow[p["name"]] = s.filter(ImageFilter.GaussianBlur(16))
            s = shadow[p["name"]]
            frame.alpha_composite(s, (int(p["x"] * W - s.width / 2),
                                      int(p["y"] * H + bases[p["name"]].height * W * p["w"] / bases[p["name"]].width / 2 - 55)))
            frame.alpha_composite(img, pos)
        enc.stdin.write(cam.finish(frame.convert("RGB"), i).tobytes())
    enc.stdin.close()
    enc.wait()


if __name__ == "__main__":
    main()
