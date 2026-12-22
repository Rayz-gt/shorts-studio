# Kaggle GPU kernel: Chatterbox Turbo voice test. The Actions job fills in SAMPLES and LINES.
# A watchdog kills the session after MAX_MIN minutes so a hang can never eat GPU quota.
import base64, json, os, subprocess, sys, threading, time

MAX_MIN = 20
SAMPLES = {}  # name -> base64 audio, filled in by pipeline/kaggle_voice.py
LINES = []    # [{"who": ..., "text": ..., "take": n}]
_wd = threading.Timer(MAX_MIN * 60, lambda: (print("WATCHDOG: time cap hit, stopping", flush=True), os._exit(2)))
_wd.daemon = True
_wd.start()
# Any crash ends the session at once instead of idling on the GPU until the watchdog.
sys.excepthook = lambda t, v, tb: (__import__("traceback").print_exception(t, v, tb), sys.stdout.flush(), os._exit(1))

T0 = time.time()
log = {"steps": {}}
def step(name):
    log["steps"][name] = round(time.time() - T0, 1)
    print(f"[{log['steps'][name]:7.1f}s] {name}", flush=True)

# Keep Kaggle's own torch/torchaudio/torchvision (a matched set); chatterbox's pins would break torchvision.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "chatterbox-tts"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "librosa", "s3tokenizer", "transformers==5.2.0",
                "diffusers==0.29.0", "conformer==0.3.2", "safetensors", "pyloudnorm", "omegaconf",
                "resemble-perth @ git+https://github.com/resemble-ai/Perth.git@master"], check=True)
step("installed")
import torch, torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS
from chatterbox.tts import ChatterboxTTS
log["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = ChatterboxTurboTTS.from_pretrained(device=dev)
orig = ChatterboxTTS.from_pretrained(device=dev) if any(l.get("model") == "orig" for l in LINES) else None
# Newer numpy/librosa give float64 mel filters; the model wants float32.
for part in [model.t3, model.s3gen, model.ve] + ([orig.t3, orig.s3gen, orig.ve] if orig else []):
    for m in part.modules():
        for k, b in list(m._buffers.items()):
            if b is not None and b.dtype == torch.float64:
                m._buffers[k] = b.float()
        for k, v in list(vars(m).items()):
            if torch.is_tensor(v) and v.dtype == torch.float64:
                setattr(m, k, v.float())
step("model loaded")

os.makedirs("/kaggle/working/out", exist_ok=True)
refs = {}
for name, b64 in SAMPLES.items():
    w = f"/tmp/ref_{name}.ogg"   # cleaned 24 kHz mono Ogg Vorbis from the Actions job (keeps the script small)
    open(w, "wb").write(base64.b64decode(b64))
    refs[name] = w

log["lines"] = []
for ln in LINES:
    torch.manual_seed(ln["take"] * 101 + 7)
    s = time.time()
    ref = refs.get(ln.get("ref", ln["who"]))
    if ln.get("model") == "orig":
        wav = orig.generate(ln["text"], audio_prompt_path=ref, exaggeration=ln.get("exaggeration", 0.5),
                            cfg_weight=ln.get("cfg", 0.5), temperature=ln.get("temperature", 0.8))
        sr = orig.sr
    else:
        wav = model.generate(ln["text"], audio_prompt_path=ref, temperature=ln.get("temperature", 0.8),
                             norm_loudness=False)  # pyloudnorm in chatterbox returns float64 and crashes
        sr = model.sr
    out = f"/kaggle/working/out/{ln.get('id', ln['who'] + '_take' + str(ln['take']))}.wav"
    ta.save(out, wav, sr)
    dur = wav.shape[-1] / sr
    log["lines"].append({**ln, "file": os.path.basename(out), "audio_s": round(dur, 2), "gen_s": round(time.time() - s, 2)})
    step(f"{ln['who']} take {ln['take']}")

json.dump(log, open("/kaggle/working/out/log.json", "w"), indent=1)
print(json.dumps(log, indent=1))
os._exit(0)
