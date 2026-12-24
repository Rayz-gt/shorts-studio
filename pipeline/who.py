"""Is this clip the same speaker as that one? WeSpeaker ResNet34 (CC BY 4.0) through sherpa-onnx, about 0.1 s a clip."""
import os, urllib.request
import numpy as np, sherpa_onnx
from ears import load16

URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
PATH = os.path.expanduser("~/.cache/speaker.onnx")


class Who:
    def __init__(self):
        if not os.path.exists(PATH):
            os.makedirs(os.path.dirname(PATH), exist_ok=True)
            urllib.request.urlretrieve(URL, PATH)
        self.x, self.seen = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=PATH, num_threads=2)), {}

    def voice(self, path):
        s = self.x.create_stream()
        s.accept_waveform(16000, load16(path)); s.input_finished()
        v = np.array(self.x.compute(s))
        return v / np.linalg.norm(v)

    def same(self, ref, path):
        """1 = identical; same person in another mood is usually .6 to .85; different people are under .5."""
        if ref not in self.seen:
            self.seen[ref] = self.voice(ref)
        return round(float(self.seen[ref] @ self.voice(path)), 2)
