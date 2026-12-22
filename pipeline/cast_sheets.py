"""Make character sheets and background plates on schnell, then cut characters out.

usage: python pipeline/cast_sheets.py runs/cast.json OUTDIR --ledger L
"""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = json.load(open(sys.argv[1]))
out, ledger = sys.argv[2], sys.argv[sys.argv.index("--ledger") + 1]
os.makedirs(out, exist_ok=True)
status = 0
for it in spec["items"]:
    pf = tempfile.mktemp(suffix=".txt")
    open(pf, "w").write(it["prompt"])
    for i in range(1, it.get("n", 1) + 1):
        raw = os.path.join(out, f"{it['name']}_{i}.jpg")
        r = subprocess.run([sys.executable, os.path.join(HERE, "cf_image.py"), "schnell", pf, raw, "--ledger", ledger])
        if r.returncode:
            status = r.returncode
            break
        if it.get("cutout"):
            from rembg import remove, new_session
            from PIL import Image
            sess = globals().setdefault("_s", new_session("isnet-general-use"))
            im = remove(Image.open(raw), session=sess)
            im.crop(im.getbbox()).save(os.path.join(out, f"{it['name']}_{i}_cut.png"))
sys.exit(status)
