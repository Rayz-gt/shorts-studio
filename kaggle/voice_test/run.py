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
log["packages"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
import torch, torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS
from chatterbox.tts import ChatterboxTTS
log["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = ChatterboxTurboTTS.from_pretrained(device=dev) if any(l.get("model", "turbo") == "turbo" for l in LINES) else None
orig = ChatterboxTTS.from_pretrained(device=dev) if any(l.get("model") == "orig" for l in LINES) else None
# Newer numpy/librosa give float64 mel filters; the model wants float32.
for part in ([model.t3, model.s3gen, model.ve] if model else []) + ([orig.t3, orig.s3gen, orig.ve] if orig else []):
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

enh = None
if any(l.get("enhance_ref") or l.get("enhance_out") is not None for l in LINES):
    # Resemble Enhance (MIT): studio-mic restoration. Its package imports deepspeed only for training,
    # so stub deepspeed out instead of installing it (and its old torch pins).
    import importlib.abc, importlib.machinery, types
    class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] == "deepspeed" else None
        def create_module(self, spec):
            m = types.ModuleType(spec.name); m.__path__ = []
            def _ga(n):
                if n.startswith("__"):
                    raise AttributeError(n)
                return type(n, (), {"__init__": lambda self, *a, **k: None})
            m.__getattr__ = _ga
            m.__file__ = f"<stub {spec.name}>"
            return m
        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, _Stub())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "resemble-enhance"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "celluloid", "ptflops", "resampy", "tabulate"], check=True)
    from resemble_enhance.enhancer.inference import enhance as _enhance
    def enh(wav_1d, sr, lambd):
        out, osr = _enhance(wav_1d.float().cpu(), sr, dev, nfe=64, solver="midpoint", lambd=lambd, tau=0.5)
        return out.cpu(), osr
    for name in list(refs):
        y, ysr = ta.load(refs[name])
        o, osr = enh(y.mean(0), ysr, 0.5)
        refs[name + "_enh"] = f"/tmp/ref_{name}_enh.wav"
        ta.save(refs[name + "_enh"], o.unsqueeze(0), osr)
    step("refs enhanced")

dia = None
if any(l.get("model") == "dia" for l in LINES):
    # Dia 1.6B (Apache 2.0) through transformers; it clones from a reference clip plus its transcript.
    import librosa
    from transformers import AutoProcessor, DiaForConditionalGeneration, pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if dev == "cuda" else -1)
    ref44, transcripts = {}, {}
    for name, path in refs.items():
        y, _ = librosa.load(path, sr=44100)
        ref44[name] = y[: 44100 * 10]
        transcripts[name] = asr(librosa.resample(ref44[name], orig_sr=44100, target_sr=16000))["text"].strip()
    log["transcripts"] = transcripts
    dproc = AutoProcessor.from_pretrained("nari-labs/Dia-1.6B-0626")
    dia = DiaForConditionalGeneration.from_pretrained("nari-labs/Dia-1.6B-0626", torch_dtype=torch.float16).to(dev)
    step("dia loaded")

log["lines"] = []
for ln in LINES:
    torch.manual_seed(ln["take"] * 101 + 7)
    s = time.time()
    ref = refs.get(ln.get("ref", ln["who"]))
    if ln.get("model") == "dia":
        rname = ln.get("ref", ln["who"])
        text = f"[S1] {transcripts[rname]} [S1] {ln['text']}"
        inputs = dproc(text=[text], audio=[ref44[rname]], padding=True, return_tensors="pt").to(dev)
        plen = dproc.get_audio_prompt_len(inputs["decoder_attention_mask"])
        outs = dia.generate(**inputs, max_new_tokens=ln.get("max_tokens", 1100), guidance_scale=3.0,
                            temperature=ln.get("temperature", 1.8), top_p=0.90, top_k=45, do_sample=True)
        outs = dproc.batch_decode(outs, audio_prompt_len=plen)
        tmp = f"/tmp/{ln.get('id', 'dia')}.wav"
        dproc.save_audio(outs, tmp)
        wav, sr = ta.load(tmp)
    elif ln.get("model") == "orig":
        wav = orig.generate(ln["text"], audio_prompt_path=ref, exaggeration=ln.get("exaggeration", 0.5),
                            cfg_weight=ln.get("cfg", 0.5), temperature=ln.get("temperature", 0.8))
        sr = orig.sr
    else:
        wav = model.generate(ln["text"], audio_prompt_path=ref, temperature=ln.get("temperature", 0.8),
                             norm_loudness=False)  # pyloudnorm in chatterbox returns float64 and crashes
        sr = model.sr
    if ln.get("enhance_out") is not None:
        o, sr = enh(wav.mean(0) if wav.dim() > 1 else wav, sr, ln["enhance_out"])
        wav = o.unsqueeze(0)
    out = f"/kaggle/working/out/{ln.get('id', ln['who'] + '_take' + str(ln['take']))}.wav"
    ta.save(out, wav, sr)
    dur = wav.shape[-1] / sr
    log["lines"].append({**ln, "file": os.path.basename(out), "audio_s": round(dur, 2), "gen_s": round(time.time() - s, 2)})
    step(f"{ln['who']} take {ln['take']}")

json.dump(log, open("/kaggle/working/out/log.json", "w"), indent=1)
print(json.dumps(log, indent=1))
os._exit(0)
