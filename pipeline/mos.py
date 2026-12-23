"""How clean does a voice sound? Microsoft's DNSMOS P.835 (MIT): speech clarity, background, overall, each 1 to 5. Studio speech is about 3.3 overall."""
import os, urllib.request
import numpy as np
from ears import load16

URL = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
POLY = ([-0.08397278, 1.22083953, 0.0052439], [-0.13166888, 1.60915514, -0.39604546], [-0.06766283, 1.11546468, 0.04602535])
_s = None


def mos(path):
    global _s
    if _s is None:
        import onnxruntime as ort
        p = os.path.expanduser("~/.cache/dnsmos.onnx")
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True); urllib.request.urlretrieve(URL, p)
        _s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    a, n = load16(path), int(9.01 * 16000)
    while 0 < len(a) < n:
        a = np.concatenate([a, a])
    raw = np.mean([_s.run(None, {"input_1": a[i:i + n][None]})[0][0] for i in range(0, len(a) - n + 1, 16000)], 0)
    return [round(float(np.polyval(c, x)), 2) for c, x in zip(POLY, raw)]
