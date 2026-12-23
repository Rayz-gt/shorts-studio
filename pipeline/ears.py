"""Whisper on the CPU. Audio is read with ffmpeg, because faster-whisper's own reader breaks with newer PyAV releases."""
import subprocess
import numpy as np


def load16(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


class Ears:
    def __init__(self, size="small.en"):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(size, device="cpu", compute_type="int8")

    def words(self, path):
        return [w for s in self.m.transcribe(load16(path), beam_size=5, word_timestamps=True)[0] for w in s.words]

    def hear(self, path):
        return " ".join(s.text.strip() for s in self.m.transcribe(load16(path), beam_size=5)[0]).strip()
