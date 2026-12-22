"""Voice + timing step.

Reads an episode JSON, speaks each line with Piper (free, offline neural TTS),
joins the lines with the gaps from the script and writes:
  build/voice.wav     mono 22.05 kHz narration track (lines + sound effects)
  build/timings.json  start/end of every line and word, used by the scene and captions

With --dry-run it skips Piper and estimates timings (for testing the scene without voices).
"""
import argparse
import json
import math
import os
import random
import struct
import sys
import wave

SR = 22050
VOICE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{loc}/{name}/{q}/{model}.{ext}"


def voice_path(model, voices_dir):
    loc, name, q = model.split("-", 2)
    lang = loc.split("_")[0]
    onnx = os.path.join(voices_dir, model + ".onnx")
    if not os.path.exists(onnx):
        import urllib.request
        os.makedirs(voices_dir, exist_ok=True)
        for ext in ("onnx", "onnx.json"):
            url = VOICE_URL.format(lang=lang, loc=loc, name=name, q=q, model=model, ext=ext)
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, os.path.join(voices_dir, f"{model}.{ext}"))
    return onnx


def speak(voice, text, length_scale):
    """Return mono int16 samples at the voice's rate."""
    try:
        from piper_tts import SynthesisConfig
    except ImportError:
        from piper import SynthesisConfig
    cfg = SynthesisConfig(length_scale=length_scale)
    out = bytearray()
    for chunk in voice.synthesize(text, syn_config=cfg):
        out += chunk.audio_int16_bytes
    return list(struct.unpack(f"<{len(out)//2}h", bytes(out))), voice.config.sample_rate


def resample(samples, src, dst):
    if src == dst:
        return samples
    n = int(len(samples) * dst / src)
    return [samples[min(len(samples) - 1, int(i * src / dst))] for i in range(n)]


def trim(samples, thresh=300):
    i, j = 0, len(samples)
    while i < j and abs(samples[i]) < thresh:
        i += 1
    while j > i and abs(samples[j - 1]) < thresh:
        j -= 1
    pad = int(0.03 * SR)
    return samples[max(0, i - pad):min(len(samples), j + pad)]


def word_times(text, start, end):
    """Spread words over the line by character length (good enough for pop captions)."""
    words = text.split()
    weights = [len(w.strip(",.!?")) + 2 for w in words]
    total = sum(weights)
    t, out = start, []
    for w, k in zip(words, weights):
        d = (end - start) * k / total
        out.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
        t += d
    return out


def sfx_squeak(dur=0.45):
    out = []
    for i in range(int(dur * SR)):
        t = i / SR
        f = 900 + 700 * math.sin(math.pi * t / dur)
        env = math.sin(math.pi * t / dur) ** 0.6
        out.append(int(9000 * env * math.sin(2 * math.pi * f * t + 3 * math.sin(2 * math.pi * 30 * t))))
    return out


def sfx_crash(dur=1.4):
    rnd = random.Random(7)
    out, lp = [], 0.0
    for i in range(int(dur * SR)):
        t = i / SR
        lp = 0.85 * lp + 0.15 * rnd.uniform(-1, 1)
        thump = math.sin(2 * math.pi * (70 - 30 * t) * t) * math.exp(-6 * t)
        env = math.exp(-3.2 * t)
        out.append(int(14000 * (0.6 * lp * env * 3 + 0.8 * thump)))
    return [max(-32000, min(32000, s)) for s in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--out", default="build")
    ap.add_argument("--voices", default=os.path.expanduser("~/.cache/piper-voices"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ep = json.load(open(a.episode))
    os.makedirs(a.out, exist_ok=True)

    loaded = {}
    track, lines, t = [], [], 0.4
    track += [0] * int(t * SR)
    for ln in ep["lines"]:
        v = ep["voices"][ln["speaker"]]
        if a.dry_run:
            samples = [0] * int((0.35 + 0.062 * len(ln["text"])) * SR)
        else:
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice
            if v["model"] not in loaded:
                loaded[v["model"]] = PiperVoice.load(voice_path(v["model"], a.voices))
            raw, rate = speak(loaded[v["model"]], ln["text"], v.get("length_scale", 1.0))
            samples = trim(resample(raw, rate, SR))
        start = t
        end = start + len(samples) / SR
        track += samples
        lines.append({"speaker": ln["speaker"], "beat": ln["beat"], "text": ln["text"],
                      "start": round(start, 3), "end": round(end, 3),
                      "words": word_times(ln["text"], start, end)})
        gap = ln.get("gap_after", 0.4)
        track += [0] * int(gap * SR)
        t = end + gap

    total = round(len(track) / SR, 3)
    beats = {l["beat"]: l for l in lines}
    # sound effects keyed to the story beats (same rule the scene uses)
    unveil = beats["speech"]["end"] + 0.2
    fall = beats["wobble"]["end"] + 0.15
    events = {"unveil": unveil, "squeak": unveil + 0.3, "fall": fall, "crash": fall + 1.05}
    events = {k: round(v, 3) for k, v in events.items()}
    for name in ("squeak", "crash"):
        at = events[name]
        fx = sfx_squeak() if name == "squeak" else sfx_crash()
        i0 = int(at * SR)
        if i0 + len(fx) > len(track):
            track += [0] * (i0 + len(fx) - len(track))
        for k, s in enumerate(fx):
            track[i0 + k] = max(-32767, min(32767, track[i0 + k] + s))

    with wave.open(os.path.join(a.out, "voice.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(struct.pack(f"<{len(track)}h", *track))
    json.dump({"duration": round(len(track) / SR, 3), "lines": lines, "events": events},
              open(os.path.join(a.out, "timings.json"), "w"), indent=1)
    print(f"voice {len(track)/SR:.2f}s, {len(lines)} lines", flush=True)


if __name__ == "__main__":
    sys.exit(main())
