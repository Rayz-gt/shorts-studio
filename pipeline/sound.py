"""All of Bin Night's sound beds, made from scratch in numpy, so there is nothing to license."""
import subprocess
import numpy as np

SR = 48000
_r = np.random.default_rng(11)


def _env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / d)


def _band(x, lo, hi):
    f = np.fft.rfft(x)
    q = np.fft.rfftfreq(len(x), 1 / SR)
    f *= 1 / (1 + (lo / np.maximum(q, 1)) ** 4) / (1 + (q / hi) ** 4)
    return np.fft.irfft(f, len(x))


def _norm(x, p):
    return x / (np.abs(x).max() + 1e-9) * p


def slam():
    n = int(1.1 * SR); t = np.arange(n) / SR
    low = np.sin(2 * np.pi * (46 * t + 34 * (1 - np.exp(-t * 26)) / 26 * 2)) * _env(n, .001, .20)
    crack = _band(_r.normal(size=n), 300, 3800) * _env(n, .0005, .035)
    rattle = _band(_r.normal(size=n), 700, 2600) * _env(n, .002, .16) * (np.sin(2 * np.pi * 23 * t) > .2)
    return _norm(low * 1.2 + crack * .55 + rattle * .10, .85)


def boom():
    n = int(.7 * SR); t = np.arange(n) / SR
    return _norm(np.sin(2 * np.pi * (52 * t + 60 * (1 - np.exp(-t * 18)) / 18)) * _env(n, .002, .17), .5)


def whoosh():
    n = int(.34 * SR); t = np.linspace(0, 1, n)
    a, b = _band(_r.normal(size=n), 250, 1100), _band(_r.normal(size=n), 1400, 6000)
    return _norm((a * (1 - t) + b * t) * np.sin(np.pi * t) ** 2, .16)


def zap():
    n = int(.42 * SR); t = np.arange(n) / SR
    gate = np.repeat(_r.random(n // 260 + 1) > .45, 260)[:n]
    buzz = np.sign(np.sin(2 * np.pi * 118 * t)) * .5 + _r.normal(size=n) * .8
    return _norm(_band(buzz * gate, 900, 9000) * _env(n, .001, .16), .20)


def fall():
    """The whistle of something dropping in from above; ends exactly as it lands."""
    n = int(.30 * SR); t = np.linspace(0, 1, n)
    tone = np.sin(2 * np.pi * np.cumsum(1500 - 1050 * t) / SR)
    return _norm((tone * .5 + _band(_r.normal(size=n), 500, 2500) * .8) * t ** 1.5, .15)


def thud():
    n = int(.6 * SR); t = np.arange(n) / SR
    body = np.sin(2 * np.pi * (58 * t + 70 * (1 - np.exp(-t * 30)) / 30)) * _env(n, .001, .10)
    rubbish = _band(_r.normal(size=n), 900, 5200) * _env(n, .002, .07) * (np.repeat(_r.random(n // 300 + 1), 300)[:n] > .35)
    return _norm(body + rubbish * .22, .55)


def click():
    n = int(.12 * SR); t = np.arange(n) / SR
    return _norm(_band(_r.normal(size=n), 1800, 7000) * _env(n, .0005, .006) + np.sin(2 * np.pi * 240 * t) * _env(n, .001, .03) * .3, .26)


def music(total):
    """Sneaky reality-TV pulse in D minor, 100 bpm: plucked bass, brushed hats, a ticking clock. Sits well under the voices."""
    n = int(total * SR); out = np.zeros(n + SR * 2)
    beat = 60 / 100
    line = [73.42, 0, 73.42, 87.31, 0, 73.42, 65.41, 69.30, 73.42, 0, 73.42, 98.0, 0, 87.31, 69.30, 65.41]
    k, step = 0, beat / 2
    while k * step < total:
        at = int(k * step * SR)
        f = line[k % 16]
        if f:
            m = int(.42 * SR); t = np.arange(m) / SR
            s = sum(np.sin(2 * np.pi * f * h * t) * np.exp(-t * (5 + 5 * h)) / h for h in range(1, 7))
            out[at:at + m] += s * .20 * np.minimum(1, t / .004)
        if k % 2:
            m = int(.05 * SR); out[at:at + m] += _band(_r.normal(size=m), 6500, 14000) * _env(m, .001, .014) * .05
        if k % 4 == 0:
            m = int(.03 * SR); t = np.arange(m) / SR
            out[at:at + m] += np.sin(2 * np.pi * 2100 * t) * _env(m, .0005, .006) * .05
        k += 1
    return out[:n]


def ambience(total):
    n = int(total * SR); t = np.arange(n) / SR
    m = SR * 8
    bed = np.tile(_norm(_band(_r.normal(size=m), 60, 420), 1), n // m + 1)[:n]
    return bed * .010 + np.sin(2 * np.pi * 50 * t) * .0035 + np.sin(2 * np.pi * 150 * t) * .0015


def mix(shots, cues, total, load):
    n = int(total * SR) + SR
    voice, fx = np.zeros(n), np.zeros(n)
    for s in shots:
        for l in s.get("lines", []):
            y = load(l["wav"]); a = int(l["start"] * SR); voice[a:a + len(y)] += y
    make = {"slam": slam, "boom": boom, "whoosh": whoosh, "zap": zap, "fall": fall, "thud": thud, "click": click}
    for k, t in cues:
        if k in make:
            y = make[k](); a = int(t * SR); y = y[:n - a]; fx[a:a + len(y)] += y
    hop = SR // 50                                             # duck the bed whenever someone talks
    e = np.array([np.abs(voice[i:i + hop]).max() for i in range(0, n, hop)])
    g, cur = np.zeros(len(e)), 0.0
    for i, v in enumerate(e):
        tgt = 1.0 if v > .02 else 0.0
        cur += (tgt - cur) * (.35 if tgt > cur else .06); g[i] = cur
    duck = 1 - .78 * np.interp(np.arange(n), np.arange(len(e)) * hop, g)
    quiet = np.ones(n)                                         # the diary room has no music: it is the honest bit
    for s in shots:
        if s.get("room") in ("diary",) or s.get("light") == "dark":
            a, b = int(s["start"] * SR), int(s["end"] * SR); quiet[a:b] = .0
    quiet = np.convolve(quiet[::480], np.ones(20) / 20, "same").repeat(480)[:n]
    quiet = np.pad(quiet, (0, n - len(quiet)), constant_values=1)
    fx *= 1 - .45 * np.interp(np.arange(n), np.arange(len(e)) * hop, g)          # nothing is allowed to sit on top of a word
    out = voice + fx + music(total + 1)[:n] * duck * quiet * .55 + ambience(total + 1)[:n]
    return np.tanh(out[: int(total * SR)] * .95)


def write(y, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ac", "2", path],
                   input=y.astype(np.float32).tobytes(), check=True)
