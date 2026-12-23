"""Voice every line of an episode with Dia 1.6B (Apache 2.0) on an ordinary CPU. No Kaggle, no GPU, no queue.

usage: python pipeline/dia_cpu.py JOBS.json REFS_DIR OUT_DIR [--shard I/N]
JOBS: [{"id": "l01", "who": "krispin", "ref": "krispin", "text": "..."}]
REFS_DIR: <ref>.wav plus <ref>.txt (transcript; made with Whisper when the .txt is missing)
Each line gets up to TAKES tries. Whisper listens back and the clearest take wins, so mangled words never ship.
DIA_TINY=1 runs the same code on a random toy model (for checking the plumbing without the weights).
"""
import difflib, json, os, re, sys, time
import numpy as np, soundfile as sf, torch
from ears import Ears

TAKES, GOOD = 4, 0.90          # stop early once a take is at least this close to the script
REPO, SR = "nari-labs/Dia-1.6B-0626", 44100
SEED = 1118 + int(os.getenv("GITHUB_RUN_ID", "0")) % 997      # a retry on another run gets fresh takes
TINY = os.getenv("DIA_TINY") == "1"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
        "eighteen nineteen").split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()


def spell(n):
    """79 -> seventy nine, so a number Whisper writes in digits still matches the script."""
    if n >= 1000:
        return spell(n // 1000) + " thousand" + (" " + spell(n % 1000) if n % 1000 else "")
    if n >= 100:
        return spell(n // 100) + " hundred" + (" " + spell(n % 100) if n % 100 else "")
    return ONES[n] if n < 20 else TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")


def words(s):
    s = re.sub(r"\([^)]*\)", " ", s.lower()).replace("'", "")
    s = re.sub(r"\d+", lambda m: f" {spell(int(m[0]))} ", re.sub(r"(?<=\d),(?=\d)", "", s))
    return re.findall(r"[a-z0-9]+", s)


def closeness(want, got):
    return difflib.SequenceMatcher(None, " ".join(words(want)), " ".join(words(got))).ratio()


class ToyEars:
    def hear(self, path):
        return "toy transcript"


def finished(want, got):
    """Dia sometimes stops a word or two early, and in comedy the last word is the joke."""
    w, g = words(want), words(got)
    same = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio() > 0.7
    return bool(g) and same(" ".join(w[-2:]), " ".join(g[-2:])) and same(w[-1], g[-1])


def load():
    from transformers import AutoProcessor, DiaForConditionalGeneration
    if TINY:
        from transformers import (DacConfig, DacModel, DiaConfig, DiaFeatureExtractor, DiaProcessor, DiaTokenizer)
        cfg = DiaConfig()
        for part, hid in ((cfg.encoder_config, 64), (cfg.decoder_config, 64)):
            part.hidden_size, part.num_hidden_layers, part.num_attention_heads = hid, 1, 2
            part.num_key_value_heads, part.head_dim, part.intermediate_size = 2, 32, 64
        d = cfg.decoder_config
        d.cross_num_attention_heads = d.cross_num_key_value_heads = 2
        d.cross_head_dim, d.cross_hidden_size = 32, 64
        proc = DiaProcessor(DiaFeatureExtractor(sampling_rate=SR, hop_length=512), DiaTokenizer(),
                            DacModel(DacConfig(sampling_rate=SR)))
        m = DiaForConditionalGeneration(cfg).eval()
        from transformers import GenerationConfig
        m.generation_config = GenerationConfig.from_pretrained(REPO)
        return proc, m
    flags = open("/proc/cpuinfo").read()
    dtype = torch.bfloat16 if ("avx512_bf16" in flags or "amx_bf16" in flags) else torch.float32
    log("cpu:", re.search(r"model name\s*:\s*(.*)", flags)[1], "dtype", dtype, "threads", torch.get_num_threads())
    return AutoProcessor.from_pretrained(REPO), DiaForConditionalGeneration.from_pretrained(REPO, dtype=dtype).eval()


def main():
    jobs, refs, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    if "--shard" in sys.argv:
        i, n = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/"))
        jobs = jobs[i::n]
    os.makedirs(out, exist_ok=True)
    ears = ToyEars() if TINY else Ears()
    ref = {}
    for r in sorted({j["ref"] for j in jobs}):
        if not os.path.exists(f"{refs}/{r}.wav"):
            log("MISSING reference", r, "- skipping its lines")
            continue
        y, sr = sf.read(f"{refs}/{r}.wav", dtype="float32", always_2d=True)
        assert sr == SR, f"{r}: {sr} Hz"
        t = f"{refs}/{r}.txt"
        y = y.mean(1)[: SR * 10]
        ref[r] = (y, open(t).read().strip() if os.path.exists(t) else ears.hear(f"{refs}/{r}.wav"))
        log("ref", r, f"{len(y) / SR:.1f}s:", ref[r][1])
    proc, model = load()
    log("model ready")
    report = []
    for j in jobs:
        if j["ref"] not in ref:
            continue
        y, script = ref[j["ref"]]
        text = f"[S1] {script} [S1] {j['text']} [S1]"      # the closing tag keeps the last word from being clipped
        inp = proc(text=[text], audio=[y], padding=True, return_tensors="pt")
        plen = proc.get_audio_prompt_len(inp["decoder_attention_mask"])
        nw = max(4, len(words(j["text"])))
        cap = 30 if TINY else int(86 * min(16, nw / 2.0 + 3.5))      # 86 audio frames a second; a runaway take stops here
        best = None
        for take in range(TAKES):
            torch.manual_seed(j.get("seed", SEED) + 101 * take)
            s = time.time()
            with torch.inference_mode():
                o = model.generate(**inp, max_new_tokens=cap, guidance_scale=3.0, temperature=j.get("temperature", 1.8),
                                   top_p=0.90, top_k=45, do_sample=True)
            p = f"{out}/{j['id']}.take{take}.wav"
            try:
                proc.save_audio(proc.batch_decode(o, audio_prompt_len=plen), p)
                a, _ = sf.read(p, dtype="float32")
            except Exception as e:
                log(j["id"], take, "decode failed:", repr(e)[:200])
                if TINY:
                    raise
                continue
            try:
                got = ears.hear(p)
            except Exception as e:                      # a take that can't be checked is still worth keeping
                log(j["id"], take, "could not listen back:", repr(e)[:200])
                got = ""
            secs, close = len(a) / SR, closeness(j["text"], got)
            rate = nw / max(secs, 0.1)
            score = close - (0.15 if rate > 5.2 else 0) - (0.10 if rate < 1.3 else 0) - (0 if finished(j["text"], got) else 0.2)
            row = {"id": j["id"], "take": take, "score": round(score, 3), "secs": round(secs, 2),
                   "heard": got, "gen_s": round(time.time() - s, 1), "file": p}
            report.append(row)
            log(json.dumps(row))
            if best is None or score > best["score"]:
                best = row
            if score >= GOOD or TINY:
                break
        if best and best["score"] < 0.5:                # noise or the wrong words: better no line than that one
            log("nothing usable for", j["id"]); best = None
        if best:
            os.replace(best["file"], f"{out}/{j['id']}.wav")
            best["chosen"] = True
        for f in os.listdir(out):
            if f.startswith(j["id"] + ".take"):
                os.remove(f"{out}/{f}")
    name = "report" + ("" if "--shard" not in sys.argv else "_" + sys.argv[sys.argv.index("--shard") + 1].split("/")[0])
    json.dump({"refs": {k: v[1] for k, v in ref.items()}, "takes": report}, open(f"{out}/{name}.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
