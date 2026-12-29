"""All of Bin Night's sound beds, made from scratch in numpy, plus the free recordings in sfx/, so there is nothing to license."""
import os, subprocess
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


def scratch():
    """Something sharp dragged through plastic, three strokes. The first thing anyone hears."""
    n = int(.62 * SR); y = np.zeros(n)
    for a, d in ((.0, .15), (.19, .13), (.35, .24)):
        m = int(d * SR); t = np.linspace(0, 1, m)
        grit = np.repeat(_r.random(m // 90 + 1), 90)[:m]
        y[int(a * SR):int(a * SR) + m] += (_band(_r.normal(size=m), 1500, 6500) * (.3 + grit) + np.sin(2 * np.pi * np.cumsum(900 + 500 * t) / SR) * .10) * np.sin(np.pi * t) ** .6
    return _norm(y, .34)


def torch():
    n = int(.5 * SR); y = np.zeros(n); c = click(); y[:len(c)] += c
    t = np.arange(n) / SR
    return y + _norm(np.sin(2 * np.pi * 41 * t) * _env(n, .02, .2), .22)


def creak():
    """An old plastic hinge."""
    n = int(1.05 * SR); t = np.linspace(0, 1, n)
    f = 95 + 70 * np.sin(np.pi * t) + 18 * np.sin(2 * np.pi * 3.1 * t)
    saw = 2 * (np.cumsum(f) / SR % 1) - 1
    return _norm(_band(saw * (.6 + .4 * np.repeat(_r.random(n // 700 + 1), 700)[:n]), 350, 2600) * np.sin(np.pi * t) ** .5, .20)


def lorry():
    """A diesel pulling up, air brakes, then two reverse beeps."""
    n = int(5.2 * SR); t = np.arange(n) / SR
    f = 34 + 9 * np.sin(np.pi * np.minimum(1, t / 2.6))
    p = np.cumsum(f) / SR
    eng = sum(np.sin(2 * np.pi * p * h) / h for h in (1, 2, 3, 5)) * (1 + .25 * np.sin(2 * np.pi * p / 2))
    y = _norm(eng + _band(_r.normal(size=n), 60, 500) * 1.2, .30) * np.minimum(1, t / 1.0) * np.minimum(1, (5.2 - t) / 1.2)
    a, m = int(2.0 * SR), int(.55 * SR)
    y[a:a + m] += _norm(_band(_r.normal(size=m), 1800, 9000) * _env(m, .02, .16), .14)
    for q in (2.9, 3.9):
        a, m = int(q * SR), int(.42 * SR); u = np.arange(m) / SR
        y[a:a + m] += np.sin(2 * np.pi * 1180 * u) * np.minimum(1, np.minimum(u, .42 - u) / .01) * .06
    return y


def clang():
    """Two steel plates meeting: a heavy knock and a ringing edge that dies slowly."""
    n = int(1.3 * SR); t = np.arange(n) / SR
    ring = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, a, d in ((187, 1, .30), (431, .7, .34), (764, .5, .26), (1193, .35, .20), (2210, .2, .11)))
    knock = np.sin(2 * np.pi * (44 * t + 50 * (1 - np.exp(-t * 24)) / 24)) * _env(n, .001, .16)
    return _norm(knock * 1.5 + ring * np.minimum(1, t / .001) * .5 + _band(_r.normal(size=n), 900, 6000) * _env(n, .0005, .03) * .5, .85)


def horn():
    """An air horn, two notes that never quite agree."""
    n = int(.62 * SR); t = np.arange(n) / SR
    y = sum(np.tanh(2.5 * np.sin(2 * np.pi * f * t + .4 * np.sin(2 * np.pi * 5.5 * t))) for f in (155.6, 196.0, 233.1))
    return _norm(_band(y, 120, 3200) * np.minimum(1, t / .03) * np.minimum(1, (.62 - t) / .12), .34)


def slurp():
    """Air rushing into a very large mouth."""
    n = int(.36 * SR); t = np.linspace(0, 1, n)
    f = 160 + 900 * t ** 2
    return _norm(_band(_r.normal(size=n), 250, 5000) * t ** 1.5 + np.sin(2 * np.pi * np.cumsum(f) / SR) * t * .9, .38) * np.minimum(1, (1 - t) / .06)


def crunch():
    """Wood and springs between steel teeth."""
    n = int(.30 * SR); y = np.zeros(n)
    for _ in range(26):
        a = int(_r.random() ** 1.6 * .24 * SR); m = min(n - a, int((.004 + .02 * _r.random()) * SR))
        lo = 200 + 1500 * _r.random()
        y[a:a + m] += _band(_r.normal(size=m), lo, lo * 3.2) * _env(m, .0004, .006) * (.4 + _r.random())
    t = np.arange(n) / SR
    return _norm(y, .5) + np.sin(2 * np.pi * 78 * t) * _env(n, .002, .06) * .25


def burp():
    """Forty tonnes of satisfaction."""
    n = int(.62 * SR); t = np.arange(n) / SR
    f = 74 - 26 * t / .62 + 7 * np.convolve(_r.normal(size=n // 480 + 1), [.3, .4, .3], "same").repeat(480)[:n]
    p = np.cumsum(f) / SR
    pulse = np.maximum(0, np.sin(2 * np.pi * p)) ** 6 * (.6 + .4 * np.sin(2 * np.pi * p / 3)) + _r.normal(size=n) * .02
    y = sum(_band(pulse, lo, hi) * g for lo, hi, g in ((60, 260, .7), (380, 700, 1.0), (850, 1250, .6), (2200, 3000, .12)))
    return _norm(y * np.minimum(1, t / .03) * np.minimum(1, (.62 - t) / .16), .5)


def scream():
    """Whatever Gary is about to eat, cut off as he bites."""
    y = recorded("scream", .55)[: int(.80 * SR)].copy()
    y *= np.minimum(1, (len(y) - np.arange(len(y))) / (.05 * SR))
    return y


def step(gait):
    """The small noise somebody makes getting about: foil, tin, wet skin, glass, card, paper, plastic, cloth."""
    if gait == "roll":                                             # an empty can going over and over
        n = int(.62 * SR); t = np.arange(n) / SR
        y = _band(_r.normal(size=n), 260, 1500) * (.55 + .45 * np.sin(2 * np.pi * 13 * t)) + .35 * np.sin(2 * np.pi * 612 * t) * (np.sin(2 * np.pi * 6.5 * t) > .8)
        return _norm(y * np.minimum(1, t / .04) * np.minimum(1, (.62 - t) / .12), .20)
    if gait in ("shuffle", "flutter"):                             # crackles
        n = int((.13 if gait == "shuffle" else .5) * SR); y = np.zeros(n)
        for _ in range(9 if gait == "shuffle" else 16):
            a = int(_r.random() * n * .8); m = min(n - a, int(.012 * SR))
            y[a:a + m] += _band(_r.normal(size=m), 2600, 9500) * _env(m, .0004, .003) * (.4 + _r.random())
        return _norm(y, .15 if gait == "shuffle" else .11)
    n = int(.22 * SR); t = np.arange(n) / SR
    noise = lambda lo, hi, d: _band(_r.normal(size=n), lo, hi) * _env(n, .0008, d)
    tone = lambda f, d: np.sin(2 * np.pi * f * t) * _env(n, .0006, d)
    y, g = {"flop": (noise(200, 1400, .025) + np.sin(2 * np.pi * (150 * t - 260 * t * t)) * _env(n, .002, .05), .26),
            "clink": (tone(2480, .05) + .6 * tone(3910, .035) + .3 * tone(6240, .02), .10),
            "rock": (tone(430, .018) + .5 * noise(500, 2600, .012), .15),
            "stomp": (tone(66, .06) * 1.4 + noise(80, 700, .02), .30),
            "flip": (noise(250, 2600, .018) + tone(140, .03), .24)}.get(gait, (noise(180, 1100, .02), .12))
    return _norm(y, g)


def pop():
    """A name strip slides in and sticks."""
    n = int(.16 * SR); t = np.arange(n) / SR
    y = _band(_r.normal(size=n), 900, 6000) * np.minimum(1, t / .09) * (t < .1) * .5
    a = int(.1 * SR); u = np.arange(n - a) / SR
    y[a:] += np.sin(2 * np.pi * (420 * u + 900 * u * u)) * _env(n - a, .001, .014) * 1.4
    return _norm(y, .20)


def bleep():
    """The recorder starting: two short tones."""
    n = int(.20 * SR); t = np.arange(n) / SR
    return np.sin(2 * np.pi * 1900 * t) * (((t % .1) < .055) * np.minimum(1, np.minimum(t % .1, np.maximum(0, .055 - t % .1)) / .004)) * .07


def tick():
    n = int(.07 * SR); t = np.arange(n) / SR
    return _norm(np.sin(2 * np.pi * 1320 * t) * _env(n, .0008, .012) + np.sin(2 * np.pi * 330 * t) * _env(n, .001, .02) * .8, .17)


def hit():
    """The brass-and-drum stab under every freeze-frame."""
    n = int(.8 * SR); t = np.arange(n) / SR
    stab = sum(np.sin(2 * np.pi * f * h * t + h) * np.exp(-t * (4 + 2.2 * h)) / h for f in (73.42, 110.0, 146.83, 174.61) for h in range(1, 9))
    return _norm(stab * np.minimum(1, t / .006) + 5 * np.sin(2 * np.pi * (50 * t + 60 * (1 - np.exp(-t * 20)) / 20)) * _env(n, .001, .15), .42)


def rewind():
    """Tape being spooled forward into the trailer."""
    n = int(.42 * SR); t = np.linspace(0, 1, n)
    f = 500 + 2300 * t ** 1.6 + 240 * np.sign(np.sin(2 * np.pi * 19 * t))
    return _norm(_band(np.sin(2 * np.pi * np.cumsum(f) / SR) + _r.normal(size=n) * .5, 400, 5200) * np.sin(np.pi * t) ** .5, .22)


def tape():
    """A camera feed being switched: a blip of static that pitches down, then a click."""
    n = int(.30 * SR); t = np.arange(n) / SR
    f = 2400 * np.exp(-t * 9) + 180
    y = _band(_r.normal(size=n), 700, 7500) * np.exp(-t * 13) + np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11) * .45
    y[int(.2 * SR):] += click()[: n - int(.2 * SR)] * 1.2
    return _norm(y, .24)


def dream():
    """Sliding into a memory: a soft glass shimmer, warm underneath."""
    n = int(1.5 * SR); t = np.arange(n) / SR
    y = sum(np.sin(2 * np.pi * f * t) * np.minimum(1, np.maximum(0, t - d) / .02) * np.exp(-np.maximum(0, t - d) * 3.4) for f, d in ((523.3, 0), (659.3, .07), (784, .14), (1046.5, .21), (1318.5, .28)))
    return _norm(y + .8 * np.sin(2 * np.pi * 130.8 * t) * np.exp(-t * 2), .16) * np.minimum(1, (1.5 - t) / .3)


def printing():
    """A till printing one line."""
    n = int(.27 * SR); t = np.arange(n) / SR
    return _norm(_band(_r.normal(size=n), 1500, 7000) * (np.sin(2 * np.pi * 62 * t) > -.2) + .5 * np.sign(np.sin(2 * np.pi * 310 * t)) * (np.sin(2 * np.pi * 62 * t) > 0), .085) * np.minimum(1, np.minimum(t, .27 - t) / .012)


def dent():
    """Thin metal buckling."""
    n = int(.22 * SR); t = np.arange(n) / SR
    y = sum(np.sin(2 * np.pi * f * t * (1 + .10 * np.exp(-t * 40))) * _env(n, .0005, d) for f, d in ((320, .05), (905, .035), (1730, .025))) + _band(_r.normal(size=n), 900, 5000) * _env(n, .0005, .015)
    y[int(.09 * SR):] += .6 * y[: n - int(.09 * SR)]
    return _norm(y, .30)


def steam():
    n = int(.9 * SR); t = np.linspace(0, 1, n)
    return _norm(_band(_r.normal(size=n), 2600, 11000) * np.minimum(1, t / .05) * (1 - t) ** 1.4, .11)


def ting():
    """The sparkle on something that thinks it is expensive."""
    n = int(.8 * SR); t = np.arange(n) / SR
    return _norm(sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, a, d in ((2093, 1, 7), (3136, .6, 9), (4186, .4, 12))) * np.minimum(1, t / .002), .10)


def lowbat():
    """The three falling notes a phone makes before it dies."""
    y = np.zeros(int(.42 * SR))
    for k, f in enumerate((1180, 990, 780)):
        m = int(.10 * SR); t = np.arange(m) / SR; a = int(k * .115 * SR)
        y[a:a + m] += np.sin(2 * np.pi * f * t) * np.minimum(1, np.minimum(t, .10 - t) / .008)
    return y * .10


def toot():
    """A paper party blower."""
    n = int(.5 * SR); t = np.arange(n) / SR
    f = 330 + 190 * np.minimum(1, t / .10) + 14 * np.sin(2 * np.pi * 27 * t)
    return _norm(_band(np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)), 300, 3600) * np.minimum(1, t / .02) * np.minimum(1, (.5 - t) / .10), .13)


def growl():
    """Gary, thinking about food. Mostly felt, with enough grit on top to come through a phone."""
    n = int(1.7 * SR); t = np.arange(n) / SR
    p = np.cumsum(31 + 6 * np.sin(2 * np.pi * .6 * t)) / SR
    y = np.sin(2 * np.pi * p) + .7 * np.sin(4 * np.pi * p) + _band(np.maximum(0, np.sin(2 * np.pi * p)) ** 5 * _r.normal(size=n), 90, 700) * 2.4
    return _norm(y * np.minimum(1, t / .15) * np.minimum(1, (1.7 - t) / .6), .34)


def recorded(name, peak):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sfx", name + ".flac"),
                          "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return _norm(np.frombuffer(raw, np.float32).astype(np.float64), peak)


def dread(total):
    """Under the dark bits: a low, slightly wrong chord and a slow heartbeat."""
    n = int(total * SR); t = np.arange(n) / SR
    pad = sum(a * np.sin(2 * np.pi * f * t + .7 * np.sin(2 * np.pi * .13 * t + f)) for f, a in ((55, 1), (58.3, .7), (110.6, .35), (164.8, .16), (233.1, .06)))
    out = pad * .05
    for k in range(int(total / .92) + 1):
        for off, a in ((0, 1), (.24, .65)):
            i, m = int((k * .92 + off) * SR), int(.22 * SR)
            if i + m < n:
                u = np.arange(m) / SR; out[i:i + m] += a * .30 * np.sin(2 * np.pi * (48 * u + 20 * (1 - np.exp(-u * 40)) / 40)) * _env(m, .004, .07)
    return out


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
    make = {"slam": slam, "boom": boom, "whoosh": whoosh, "zap": zap, "fall": fall, "thud": thud, "click": click,
            "scratch": scratch, "torch": torch, "creak": creak, "lorry": lorry,
            "clang": clang, "tick": tick, "hit": hit, "rewind": rewind, "horn": horn, "pop": pop, "bleep": bleep, "slurp": slurp, "crunch": crunch, "burp": burp, "scream": scream, "tape": tape, "dream": dream, "print": printing, "dent": dent, "steam": steam, "ting": ting, "lowbat": lowbat, "toot": toot, "growl": growl,
            "crowd": lambda: recorded("crowd", .50), "shutter": lambda: recorded("shutter", .30)}
    for k in ("shuffle", "flop", "roll", "clink", "rock", "flutter", "stomp", "waddle", "flip"):
        make[k] = lambda k=k: step(k)
    for k, t in cues:
        if k in make:
            y = make[k](); a = max(0, int(t * SR)); y = y[:n - a]; fx[a:a + len(y)] += y
    hop = SR // 50                                             # duck the bed whenever someone talks
    e = np.array([np.abs(voice[i:i + hop]).max() for i in range(0, n, hop)])
    g, cur = np.zeros(len(e)), 0.0
    for i, v in enumerate(e):
        tgt = 1.0 if v > .02 else 0.0
        cur += (tgt - cur) * (.35 if tgt > cur else .06); g[i] = cur
    duck = 1 - .78 * np.interp(np.arange(n), np.arange(len(e)) * hop, g)
    dark = np.zeros(n)
    quiet = np.ones(n)                                         # the diary room has no music: it is the honest bit
    for s in shots:
        if s.get("room") in ("diary",) or s.get("light") == "dark" or s.get("wall") or s.get("lorry") or s.get("creaks"):
            a, b = int((min(s["creaks"]) if s.get("creaks") else s["start"]) * SR), int(s["end"] * SR); quiet[a:b] = .0
            if s.get("room") != "diary":
                dark[a:b] = 1
    quiet = np.convolve(quiet[::480], np.ones(20) / 20, "same").repeat(480)[:n]
    quiet = np.pad(quiet, (0, n - len(quiet)), constant_values=1)
    dark = np.convolve(dark[::480], np.ones(20) / 20, "same").repeat(480)[:n]
    fx *= 1 - .66 * np.interp(np.arange(n), np.arange(len(e)) * hop, g)          # nothing is allowed to sit on top of a word
    lift = np.ones(n)
    if shots and shots[-1]["kind"] == "card":                                    # nobody talks over the last question, so the music carries it
        lift[int(shots[-1]["start"] * SR):] = 2.6
    out = voice + fx + music(total + 1)[:n] * lift * duck * quiet * .55 + dread(total + 1)[:n] * dark * (.45 + .55 * duck) + ambience(total + 1)[:n]
    return np.tanh(out[: int(total * SR)] * .95)


def write(y, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ac", "2", path],
                   input=y.astype(np.float32).tobytes(), check=True)
