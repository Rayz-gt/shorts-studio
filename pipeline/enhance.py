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
import torch, torchaudio as ta
from resemble_enhance.enhancer.inference import enhance

i = sys.argv.index("--")
out, lambds, files = sys.argv[1], [float(x) for x in sys.argv[2:i]], sys.argv[i + 1:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(out, exist_ok=True)
for f in files:
    y, sr = ta.load(f)
    for l in lambds:
        o, osr = enhance(y.mean(0), sr, dev, nfe=64, solver="midpoint", lambd=l, tau=0.5)
        name = os.path.splitext(os.path.basename(f))[0]
        ta.save(os.path.join(out, f"{name}_enh{l}.wav"), o.unsqueeze(0).cpu(), osr)
        print("done", name, l, flush=True)
