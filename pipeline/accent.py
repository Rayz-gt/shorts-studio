"""Which English accent does each clip sound like? usage: python pipeline/accent.py CLIP...
CommonAccent (ECAPA, trained on 16 English accents from Common Voice). Prints the three likeliest and how sure it is of a British Isles accent."""
import os, subprocess, sys
import numpy as np, torch
from speechbrain.inference.classifiers import EncoderClassifier

HOME = {"england", "scotland", "wales", "ireland"}
m = EncoderClassifier.from_hparams(source="Jzuluaga/accent-id-commonaccent_ecapa", savedir="/tmp/accent")
names = m.hparams.label_encoder.ind2lab
for f in sys.argv[1:]:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], stdout=subprocess.PIPE, check=True).stdout
    p = m.classify_batch(torch.from_numpy(np.frombuffer(raw, np.float32).copy())[None])[0].squeeze()
    p = torch.softmax(p * 30, -1).tolist()                    # it returns cosines; 30 is the scale it was trained with
    top = sorted(range(len(p)), key=lambda i: -p[i])[:3]
    print("ACCENT", os.path.basename(f), f"home={sum(v for i, v in enumerate(p) if names[i] in HOME):.2f}", " ".join(f"{names[i]}:{p[i]:.2f}" for i in top), flush=True)
