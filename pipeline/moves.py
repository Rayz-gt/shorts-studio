"""How rubbish gets about. Nobody has legs: Krispin shuffles, Dent rolls, Nana Peel flops, and so on.

block() decides who moves in a shot, where() says where somebody is at a moment and how their body is thrown about.
"""
import math, random

# gait, how many steps for a normal move
GAIT = {"krispin": ("shuffle", 4), "nana_peel": ("flop", 2), "dent": ("roll", 1), "margo": ("clink", 3), "skye": ("rock", 3), "tally": ("flutter", 2),
        "watts": ("stomp", 2), "button": ("waddle", 4), "pepper": ("flip", 1)}
ENTER_S, STEP_S = .80, .45


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def body(gait, n, u, d):
    """Part-way (0 to 1) through a move of d screen widths: (how far along, tilt in degrees, lift in frame heights, squash)."""
    side, p = (1 if d > 0 else -1), u * n
    k, f = math.floor(min(p, n - 1e-6)), p - math.floor(min(p, n - 1e-6))
    hop = math.sin(math.pi * f)
    if gait == "shuffle":
        return (k + smooth(f * 1.25)) / n, 8 * hop * (1 if k % 2 else -1), .010 * hop, 0
    if gait == "roll":
        return smooth(u), 360 * side * smooth(u), .006 * abs(math.sin(u * 14)), 0
    if gait == "flip":
        q = u * 4
        return (math.floor(q) + smooth(q % 1)) / 4 if u < 1 else 1, 90 * side * (min(3, math.floor(q)) + smooth(q - min(3, math.floor(q)))), 0, 0
    if gait == "flop":
        return (k + smooth(f)) / n, 14 * side * math.cos(math.pi * f), .075 * hop, .20 * math.cos(2 * math.pi * f)
    if gait == "clink":
        return (k + smooth(f)) / n, 4 * side * hop, .016 * hop, 0
    if gait == "rock":
        return smooth(u), 13 * math.sin(math.pi * p) * (1 - u * .5), 0, 0
    if gait == "flutter":
        return smooth(u), 16 * math.sin(2 * math.pi * p) * (1 - u), .045 * math.sin(math.pi * u), .05 * math.sin(4 * math.pi * u)
    if gait == "stomp":
        return (k + smooth(f)) / n, 5 * side * hop, .032 * hop, .10 * (f < .2) * (k > 0)
    return (k + smooth(f)) / n, 13 * hop * (1 if k % 2 else -1), .008 * hop, 0


def block(s, before):
    """Moves for one timed shot: [(who, from second, to second, x from, x to)]. `before` is the shot that came just ahead of it."""
    if not s["cast"] or not s["lines"] or s["light"] == "dark" or s["wall"] or s["next"] or s.get("stay") or s["creaks"] or s["room"] in ("diary", "street") or s["cam"] == "creep":
        return []
    r, first, out = random.Random(f"{s['seed']}{s['lines'][0]['id']}"), s["lines"][0], []
    at = {c[0]: c[1] for c in s["cast"]}
    asleep = {c[0] for c in s["cast"] if len(c) > 4 and "wake" in c[4]}
    fixed = asleep | set(s["lands"])
    if s["slam"]:                                                 # panic: everybody rushes about at once
        for k, (w, x) in enumerate(at.items()):
            d, a = (.06 if k % 2 else -.06), s["slam"] + .25 + r.random() * .35
            out += [(w, a, a + .45, x, x + d), (w, a + .55 + r.random() * .3, a + 1.4, x + d, x)]
        return out
    was = {c[0] for c in before["cast"]} if before and before["room"] == s["room"] else set()
    who = first["who"]
    if before and who in at and who not in fixed and who not in was and len(at) <= 3:                       # comes in from the nearer side
        x = at[who]
        side = 1 if x > .5 or (x == .5 and r.random() < .5) else -1
        out.append((who, s["start"], max(s["start"] + ENTER_S, first["start"] + .30), .5 + side * .74, x))
    if len(at) == 2:
        for a, l in zip(s["lines"], s["lines"][1:]):              # squaring up: the angry one closes in, the other backs off
            me, you = l["who"], a["who"]
            if me != you and me in at and you in at and not fixed & {me, you} and (l.get("mood") == "angry" or s["cam"] == "shake"):
                d = 1 if at[you] > at[me] else -1
                out.append((me, l["start"] - .05, l["start"] + STEP_S, at[me], at[me] + .07 * d))
                back = min(.86, max(.14, at[you] + .035 * d))
                out.append((you, l["start"] + .10, l["start"] + STEP_S + .15, at[you], back))
                break
    if len(at) == 1 and who in at and who not in fixed and not out and first["end"] - first["start"] > 1.6 and s["cam"] in ("push", "still", "shake"):
        d, a = r.choice((-.06, .06)), first["start"] + .35            # can't keep still while they talk
        b = max(a + .9, first["end"] - .5)
        out += [(who, a, a + STEP_S, at[who], at[who] + d), (who, b, b + STEP_S, at[who] + d, at[who])]
    return out


def where(moves, who, x, t):
    """(x, tilt, lift, squash, moving) of somebody whose place in the shot is x."""
    mine = [m for m in moves if m[0] == who]
    for _, a, b, x0, x1 in reversed(mine):
        if t >= b:
            return x1, 0, 0, 0, False
        if t >= a:
            gait, n = GAIT.get(who, ("waddle", 3))
            p, tilt, lift, squash = body(gait, n if abs(x1 - x0) > .2 else max(1, n // 2) if gait != "roll" else 1, (t - a) / (b - a), x1 - x0)
            if gait in ("roll", "flip") and abs(x1 - x0) < .2:     # too short to go all the way round: a menacing tilt
                p, tilt, lift, squash = body("rock", 1, (t - a) / (b - a), x1 - x0)
            return x0 + (x1 - x0) * p, tilt, lift, squash, True
    return (mine[0][3] if mine else x), 0, 0, 0, False


def sounds(moves):
    """One small sound per step."""
    out = []
    for who, a, b, x0, x1 in moves:
        gait, n = GAIT.get(who, ("waddle", 3))
        n = n if abs(x1 - x0) > .2 else max(1, n // 2)
        once = gait in ("roll", "flutter")
        out += [(gait, a)] if once else [(gait, a + (b - a) * (k + (1 if gait in ("flop", "stomp", "clink", "flip") else .3)) / n) for k in range(n)]
    return out
