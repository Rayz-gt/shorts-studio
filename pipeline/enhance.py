"""Studio-mic restoration with Resemble Enhance (MIT), CPU or GPU.

usage: python pipeline/enhance.py OUTDIR LAMBD [LAMBD ...] -- in1.wav in2.wav ...
LAMBD = denoise strength 0..1 (low keeps the grit). Writes OUTDIR/<name>_enh<lambd>.wav
"""
import importlib.abc, importlib.machinery, os, sys, types


class _DeepspeedStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """resemble-enhance imports deepspeed only for training; stub it rather than install it."""
    def find_spec(self, name, path, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] == "deepspeed" else None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__, m.__file__ = [], f"<stub {spec.name}>"
        def ga(n):
            if n.startswith("__"):
                raise AttributeError(n)
            return type(n, (), {"__init__": lambda self, *a, **k: None})
        m.__getattr__ = ga
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _DeepspeedStub())
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):   # newer torch dropped TorchScript; the decorated function runs fine as plain Python
    torch.jit.script = lambda f=None, *a, **k: f
from resemble_enhance.enhancer.inference import enhance

i = sys.argv.index("--")
out, lambds, files = sys.argv[1], [float(x) for x in sys.argv[2:i]], sys.argv[i + 1:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
from pathlib import Path
from huggingface_hub import snapshot_download   # the package's own downloader needs git-lfs; use the hub API
run_dir = Path(snapshot_download("ResembleAI/resemble-enhance", allow_patterns=["enhancer_stage2/*", "enhancer_stage2/**"])) / "enhancer_stage2"
os.makedirs(out, exist_ok=True)
for f in files:
    y, sr = sf.read(f, dtype="float32", always_2d=True)   # soundfile: torchaudio's load/save are gone in new versions
    y = torch.from_numpy(y.mean(1))
    for l in lambds:
        o, osr = enhance(y, sr, dev, nfe=64, solver="midpoint", lambd=l, tau=0.5, run_dir=run_dir)
        name = os.path.splitext(os.path.basename(f))[0]
        sf.write(os.path.join(out, f"{name}_enh{l}.wav"), o.cpu().numpy(), osr)
        print("done", name, l, flush=True)
