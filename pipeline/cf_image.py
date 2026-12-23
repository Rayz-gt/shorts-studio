"""One image from Cloudflare Workers AI, behind the usage guard.

usage: python pipeline/cf_image.py MODEL PROMPT_FILE OUT [--w 576 --h 1024 --seed 7 --ref a.png ...] --ledger L
MODEL: schnell (flux-1-schnell, 1024x1024 only) or klein (flux-2-klein-4b, any size, up to 4 reference images)
Needs CF_ACCOUNT_ID and CF_API_TOKEN.
"""
import argparse, base64, json, math, os, subprocess, sys, urllib.request, uuid

GUARD = [sys.executable, os.path.join(os.path.dirname(__file__), "usage_guard.py")]
MODELS = {"schnell": "@cf/black-forest-labs/flux-1-schnell", "klein": "@cf/black-forest-labs/flux-2-klein-4b"}


def tiles(w, h):
    return math.ceil(w / 512) * math.ceil(h / 512)


def neurons(model, w, h, steps, refs):
    # Pricing page, Dec 2026. Rounded up 10% so the guard over-counts, never under.
    if model == "schnell":
        n = 4 * 4.80 + steps * 9.60          # always 1024x1024 = 4 tiles
    else:
        n = tiles(w, h) * 26.05 + sum(tiles(*r) for r in refs) * 5.37
    return math.ceil(n * 1.1)


def multipart(fields, files):
    b = uuid.uuid4().hex
    out = b""
    for k, v in fields.items():
        out += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, path in files.items():
        out += (f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{os.path.basename(path)}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + open(path, "rb").read() + b"\r\n"
    return out + f"--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("prompt_file")
    ap.add_argument("out")
    ap.add_argument("--w", type=int, default=576)
    ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--ledger", required=True)
    a = ap.parse_args()
    prompt = open(a.prompt_file).read().strip()
    refs = []
    if a.ref:
        from PIL import Image
        refs = [Image.open(r).size for r in a.ref]
    est = neurons(a.model, a.w, a.h, a.steps, refs)
    r = subprocess.run(GUARD + ["reserve", "cloudflare_neurons", str(est), "--ledger", a.ledger,
                                "--note", f"{a.model} {os.path.basename(a.out)}"], capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    if r.returncode:
        sys.exit(r.returncode)

    url = f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CF_ACCOUNT_ID']}/ai/run/{MODELS[a.model]}"
    hdr = {"Authorization": f"Bearer {os.environ['CF_API_TOKEN']}"}
    if a.model == "schnell":
        body = json.dumps({"prompt": prompt[:2048], "steps": min(a.steps, 8)}).encode()
        hdr["Content-Type"] = "application/json"
    else:
        body, hdr["Content-Type"] = multipart(
            {"prompt": prompt, "width": a.w, "height": a.h, "seed": a.seed},
            {f"input_image_{i}": p for i, p in enumerate(a.ref[:4])})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, hdr), timeout=120) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        sys.exit(f"Cloudflare error {e.code}: {e.read()[:500]!r}")
    img = (data.get("result") or {}).get("image")
    if not img:
        sys.exit(f"no image in reply: {str(data)[:500]}")
    with open(a.out, "wb") as f:
        f.write(base64.b64decode(img))
    print(f"{a.out}: about {est} neurons charged to the guard", file=sys.stderr)


if __name__ == "__main__":
    main()
