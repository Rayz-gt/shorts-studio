# Kaggle GPU kernel: turns still frames into short animated clips with FastWan 2.2 TI2V 5B (Apache 2.0). The Actions job fills in SAMPLES and LINES.
# A watchdog kills the session after MAX_MIN minutes so a hang can never eat GPU quota.
import base64, io, json, os, subprocess, sys, threading, time

MAX_MIN = 20
SAMPLES = {}  # name -> base64 picture, 704 x 1280
LINES = []    # [{"id": ..., "image": name, "prompt": ..., "seed": n, "frames": 81}]
threading.Timer(MAX_MIN * 60, lambda: (print("WATCHDOG", flush=True), os._exit(2))).start()
sys.excepthook = lambda t, v, tb: (__import__("traceback").print_exception(t, v, tb), sys.stdout.flush(), os._exit(1))
os.environ["HF_HOME"] = "/tmp/hf"; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def step(x):
    with open(OUT + "/log.txt", "a") as f: f.write(f"[{time.time() - T0:7.1f}s] {x}\n")
    print(f"[{time.time() - T0:7.1f}s] {x}", flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "ftfy", "imageio", "imageio-ffmpeg"], check=True)
import torch
from huggingface_hub import snapshot_download
step(f"installed; {torch.__version__}; " + subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout)
M = snapshot_download("FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", ignore_patterns=["assets/*", "examples/*"])
step("downloaded")


def words(q):
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel
    tok = AutoTokenizer.from_pretrained(M, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(M, subfolder="text_encoder", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda:0").eval()
    out = {}
    with torch.no_grad():
        for l in LINES:
            x = tok([l["prompt"]], padding="max_length", max_length=512, truncation=True, return_tensors="pt")
            e = enc(x.input_ids.to("cuda:0"), x.attention_mask.to("cuda:0")).last_hidden_state[0].float().cpu()
            e[int(x.attention_mask.sum()):] = 0
            out[l["id"]] = e
    torch.save(out, "/tmp/words.pt")


def work(gpu, jobs):
    import torch, imageio, numpy as np
    from PIL import Image
    from diffusers import WanImageToVideoPipeline, WanTransformer3DModel, AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
    dev = f"cuda:{gpu}"

    class Three(FlowMatchEulerDiscreteScheduler):
        """The three steps this model was distilled for: guess the clean picture, add noise back, guess again."""
        def set_timesteps(self, num_inference_steps=None, device=None, **k):
            self.sigmas = torch.tensor([1.0, .757, .522, 0.0], device=device); self.timesteps = self.sigmas[:-1] * 1000
            self.num_inference_steps, self.k = 3, 0
        def step(self, v, t, sample, return_dict=True, **k):
            a, b = self.sigmas[self.k], self.sigmas[self.k + 1]; self.k += 1
            clean = sample.float() - a * v.float()
            x = (1 - b) * clean + b * torch.randn_like(clean)
            return (x.to(sample.dtype),)

    tr = WanTransformer3DModel.from_pretrained(M, subfolder="transformer", torch_dtype=torch.float16, low_cpu_mem_usage=True)
    vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32)
    base = FlowMatchEulerDiscreteScheduler()
    pipe = WanImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=Three.from_config(base.config), transformer=tr, expand_timesteps=True)
    vae.to(dev); vae.enable_tiling()
    first = pipe.prepare_latents
    def prepare(*a, **k):                      # 10 GB + 3 GB do not fit on a 15 GB card together: one at a time
        r = first(*a, **k); vae.to("cpu"); torch.cuda.empty_cache(); tr.to(dev)
        return r
    pipe.prepare_latents = prepare
    step(f"gpu {gpu} ready")
    E = torch.load("/tmp/words.pt")
    for l in jobs:
        try:
            t = time.time(); tr.to("cpu"); vae.to(dev); torch.cuda.empty_cache()
            im = Image.open(io.BytesIO(base64.b64decode(SAMPLES[l["image"]]))).convert("RGB").resize((704, 1280))
            torch.manual_seed(l.get("seed", 1)); torch.cuda.manual_seed_all(l.get("seed", 1))
            with torch.no_grad():
                z = pipe(image=im, prompt_embeds=E[l["id"]][None].to(dev, torch.float16), height=1280, width=704, num_frames=l.get("frames", 81), num_inference_steps=3,
                         guidance_scale=1.0, output_type="latent", generator=torch.Generator(dev).manual_seed(l.get("seed", 1))).frames
                a = time.time(); bad = bool(torch.isnan(z).any())
                tr.to("cpu"); torch.cuda.empty_cache(); vae.to(dev)
                mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev); std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
                v = vae.decode((z.to(dev).float() * std + mean), return_dict=False)[0][0]
            v = ((v.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 3, 0).cpu().numpy()
            imageio.mimwrite(f"{OUT}/{l['id']}.mp4", list(v), fps=24, codec="libx264", output_params=["-crf", "13", "-pix_fmt", "yuv420p"], macro_block_size=1)
            step(f"{l['id']}: {v.shape} steps {a - t:.0f}s decode {time.time() - a:.0f}s nan={bad}")
        except Exception as e:
            __import__("traceback").print_exc(); step(f"{l['id']} FAILED {type(e).__name__}: {str(e)[:300]}"); torch.cuda.empty_cache()


import torch.multiprocessing as mp
ctx = mp.get_context("fork")                    # nothing has touched the graphics cards in this process yet
def go(f, *a):
    q = ctx.Process(target=f, args=a); q.start(); return q
q = go(words, None); q.join(); step(f"prompts read ({q.exitcode})")
n = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout)
ps = []
for g in range(n):
    ps.append(go(work, g, LINES[g::n])); time.sleep(45)              # not both reading 20 GB into memory at once
[x.join() for x in ps]
step("done " + str([x.exitcode for x in ps])); os._exit(0)
