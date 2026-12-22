"""Word-pop captions (ASS) from build/timings.json, burned in by ffmpeg/libass."""
import json
import sys

W, H = 1080, 1920
SPEAKER_COLOUR = {"narrator": "&H00FFFFFF", "mayor": "&H0045D7FF"}  # ASS is &HAABBGGRR
HIGHLIGHT = "&H0000F2FF"


def ts(t):
    t = max(0.0, t)
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def groups(words, size=3):
    out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) == size or w["w"][-1] in ",.!?":
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def main(timings, out, title):
    T = json.load(open(timings))
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Luckiest Guy,96,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,2,0,1,7,4,2,60,60,560,1
Style: Title,Luckiest Guy,88,&H0000F2FF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,3,0,1,7,4,8,60,60,190,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = [f"Dialogue: 1,{ts(0)},{ts(2.6)},Title,,0,0,0,,{{\\fad(150,300)\\t(0,180,\\fscx112\\fscy112)\\t(180,320,\\fscx100\\fscy100)}}{title}"]
    for line in T["lines"]:
        base = SPEAKER_COLOUR.get(line["speaker"], "&H00FFFFFF")
        for g in groups(line["words"]):
            g_end = g[-1]["e"]
            for i, w in enumerate(g):
                end = g[i + 1]["s"] if i + 1 < len(g) else g_end + 0.12
                parts = []
                for j, x in enumerate(g):
                    word = x["w"].upper()
                    if j == i:
                        parts.append(f"{{\\c{HIGHLIGHT}\\fscx118\\fscy118}}{word}{{\\c{base}\\fscx100\\fscy100}}")
                    else:
                        parts.append(word)
                pop = "\\t(0,70,\\fscx108\\fscy108)\\t(70,140,\\fscx100\\fscy100)" if i == 0 else ""
                ev.append(f"Dialogue: 0,{ts(w['s'])},{ts(end)},Cap,,0,0,0,,{{\\c{base}{pop}}}" + " ".join(parts))
    open(out, "w").write(head + "\n".join(ev) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "SMALL TOWN, BIG MESS")
