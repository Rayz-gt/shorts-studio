"""Whisper on the CPU. Audio is read with ffmpeg, because faster-whisper's own reader breaks with newer PyAV releases."""
import difflib, re, subprocess
import numpy as np

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
        "eighteen nineteen").split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()


def spell(n):
    """79 -> seventy nine, so a number Whisper writes in digits still matches the script."""
    if n >= 1000:
        return spell(n // 1000) + " thousand" + (" " + spell(n % 1000) if n % 1000 else "")
    if n >= 100:
        return spell(n // 100) + " hundred" + (" " + spell(n % 100) if n % 100 else "")
    return ONES[n] if n < 20 else TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")


def words(s):
    s = re.sub(r"\([^)]*\)", " ", s.lower()).replace("'", "")
    s = re.sub(r"\d+", lambda m: f" {spell(int(m[0]))} ", re.sub(r"(?<=\d),(?=\d)", "", s))
    return re.findall(r"[a-z0-9]+", s)


def closeness(want, got):
    return difflib.SequenceMatcher(None, " ".join(words(want)), " ".join(words(got)), autojunk=False).ratio()


def finished(want, got):
    """Dia sometimes stops a word or two early, and in comedy the last word is the joke."""
    w, g = words(want), words(got)
    same = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio() > 0.7
    return bool(g) and same(" ".join(w[-2:]), " ".join(g[-2:])) and same(w[-1], g[-1])


def load16(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


class Ears:
    def __init__(self, size="small.en"):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(size, device="cpu", compute_type="int8")

    def words(self, path, names=None):
        """names: unusual words to expect, so Gary is not heard as scary."""
        return [w for s in self.m.transcribe(load16(path), beam_size=5, word_timestamps=True, hotwords=names)[0] for w in s.words]

    def hear(self, path):
        return " ".join(s.text.strip() for s in self.m.transcribe(load16(path), beam_size=5)[0]).strip()
