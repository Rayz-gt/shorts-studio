"""Fetch short reference clips for the cast from the VCTK Corpus (CC BY 4.0) without downloading all 11 GB.

usage: python pipeline/vctk_refs.py season/voices.json OUTDIR
Reads single files out of the remote zip with range requests. Writes OUTDIR/<speaker>.wav (44.1 kHz mono, ~9 s) and .txt
"""
import json, os, re, subprocess, sys, tempfile, time
from remotezip import RemoteZip

URLS = os.environ["VCTK_URLS"].split() if "VCTK_URLS" in os.environ else ["https://huggingface.co/datasets/confit/vctk-full/resolve/main/vctk.zip",
        "https://huggingface.co/datasets/arampacha/vctk_22kHz/resolve/main/raw_data.zip",
        "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip",
        "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip",]
WANT_S = 9.0


def spk_list(spec):
    out = []
    for k, v in spec.items():
        if k.startswith("_"):
            continue
        out += [v[f].split(":")[1] for f in ("ref", "alt") if v.get(f, "").startswith("vctk:")]
    return sorted(set(out))


def dur(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                                capture_output=True, text=True, check=True).stdout)


class Zip:
    """Remote zip that shrugs off a flaky server: Edinburgh's mirrors only honour range requests some of the time."""
    def __init__(self):
        self.z = None
        self.connect()
        self.names = self.z.namelist()

    def connect(self):
        for t in range(12):
            u = URLS[self.order[t % len(self.order)]] if hasattr(self, "order") else URLS[t % len(URLS)]
            try:
                self.z = RemoteZip(u)
                if not hasattr(self, "order"):             # stay on this mirror: names differ between them
                    self.order = [t % len(URLS)]
                    print("source:", u, len(self.z.namelist()), "files", flush=True)
                return
            except Exception as e:
                print("no luck with", u, type(e).__name__, str(e)[:160], flush=True)
                time.sleep(min(20, 1 + 2 * t))
        sys.exit("could not open any VCTK source")

    def read(self, name):
        for t in range(40):                                # the file list is already here, so just ask again: no reconnect
            try:
                return self.z.read(name)
            except Exception as e:
                time.sleep(min(5, .3 + .2 * t))
        sys.exit(f"could not read {name}")


def main():
    spec, out = json.load(open(sys.argv[1])), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    z = Zip()
    names = z.names
    print("for example:", [n for n in names if n.endswith((".flac", ".wav"))][:2], [n for n in names if n.endswith(".txt")][:2], flush=True)
    for n in names:
        if n.endswith("speaker-info.txt"):
            info = z.read(n).decode(errors="replace")
            open(os.path.join(out, "speaker-info.txt"), "w").write(info)
            for s in spk_list(spec):
                print([l for l in info.splitlines() if re.match(rf"p?{s[1:]}\b", l)][:1])
    tmp = tempfile.mkdtemp()
    for s in spk_list(spec):
        audio = {}
        for n in names:
            m = re.search(rf"/{s}_(\d+)(?:_mic1)?\.(flac|wav)$", n)
            if m:
                audio[int(m[1])] = n
        texts = {int(re.search(r"_(\d+)\.txt$", n)[1]): n for n in names if re.search(rf"/{s}_\d+\.txt$", n)}
        clips, words, total = [], [], 0.0
        for i in sorted(set(audio) & set(texts)):
            if i < 5:                                   # the first lines are lists; start at the rainbow passage
                continue
            t = z.read(texts[i]).decode(errors="replace").strip()
            f = os.path.join(tmp, f"{s}_{i}" + os.path.splitext(audio[i])[1])
            open(f, "wb").write(z.read(audio[i]))
            w = f + ".trim.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f, "-ac", "1", "-ar", "44100", "-af",
                            "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,areverse,"
                            "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.12,areverse", w], check=True)
            d = dur(w)
            if total + d > WANT_S + 1.5 and clips:
                continue
            clips.append(w); words.append(t); total += d
            if total >= WANT_S - 1.5:
                break
        if not clips:
            print("nothing found for", s, flush=True)
            continue
        lst = os.path.join(tmp, s + ".lst")
        open(lst, "w").write("".join(f"file '{c}'\n" for c in clips))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-af",
                        "loudnorm=I=-18:TP=-2", "-ac", "1", "-ar", "44100", os.path.join(out, s + ".wav")], check=True)
        open(os.path.join(out, s + ".txt"), "w").write(" ".join(words))
        print(s, f"{total:.1f}s", " ".join(words))


if __name__ == "__main__":
    main()
