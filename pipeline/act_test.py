"""Try the same acted exchange on different voice models, to hear which one can really act.

usage: python pipeline/act_test.py make ENGINE LINE_ID REFS OUT     ENGINE: vox, qwen, dia, higgs or given
       python pipeline/act_test.py convert LINE_ID REFS OUT          every take again in the character's own voice (Chatterbox VC, MIT)
       python pipeline/act_test.py judge LINE_ID REFS OUT            words, cleanness, same person, pitch and loudness movement -> OUT/ID.json
"""
import glob, json, os, sys, time

VOICE = {"krispin": "a nineteen year old lad from Peckham in south London, a roadman, light and slightly hoarse voice, strong modern London street accent",
         "nana_peel": "a very old English grandmother from the East End of London, wobbly, warm, mischievous voice, strong London accent",
         "lid": "a cheeky English television host in his forties, warm rich voice with a grin in it, British accent, loves causing trouble",
         "button": "a small English boy, about six years old, sweet high voice, British accent"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def line(i):
    d = json.load(open(os.getenv("ACT_FILE") or "season/act_test.json"))
    if isinstance(d, dict):                          # an episode: the delivery note is its "style", sounds like (gasps) sit in "dia"
        d = [{**l, "how": l["style"], "dia": l.get("dia", l["text"])} for sh in d["shots"] for l in sh.get("lines", [])]
    return next(x for x in d if x["id"] == i)


def make(engine, i, refs, out):
    if engine != "given":
        import numpy as np, soundfile as sf, torch
    j, cast = line(i), json.load(open("season/voices.json"))
    ref, said = f"{refs}/{j['who']}.wav", cast[j["who"]]["prompt"]
    if engine == "given":                            # recorded elsewhere (another service, or a person acting): only the voice is changed
        import shutil
        for t, f in enumerate(sorted(glob.glob(f"given/{i}.*"))):
            shutil.copy(f, f"{out}/{i}.given{t}{os.path.splitext(f)[1]}")
        return
    if engine == "vox":
        import vox                                     # first: it patches torch.jit for the package
        from voxcpm import VoxCPM
        m = VoxCPM.from_pretrained(vox.fetch(), load_denoiser=False, optimize=False, device="cpu")
        for t in range(8):
            torch.manual_seed(500 + t)
            y = m.generate(text=f"({j['how']}){j['text']}", reference_wav_path=ref, cfg_value=(2.0, 2.8)[t % 2], inference_timesteps=10,
                           max_len=int(6.25 * (len(j["text"].split()) / 1.4 + 5)), retry_badcase=False)
            sf.write(f"{out}/{i}.vox{t}.wav", np.asarray(y, np.float32), m.tts_model.sample_rate); log(engine, t)
    elif engine == "qwen":
        from qwen_tts import Qwen3TTSModel
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
        for t in range(8):
            torch.manual_seed(500 + t)
            y, sr = m.generate_voice_design(text=j["text"], language="English", instruct=f"{VOICE[j['who']]}. {j['how']}. A real person caught on a hidden camera: natural, messy and unscripted, never like reading aloud or presenting.",
                                            max_new_tokens=int(12.5 * (len(j["text"].split()) / 1.4 + 5)))
            sf.write(f"{out}/{i}.qwen{t}.wav", y[0], sr); log(engine, t)
    elif engine in ("higgs", "higgsown"):             # higgsown: no recording to copy, the voice it would pick by itself
        import librosa
        from higgs import load
        m, tok = load(); log("loaded")
        y = torch.from_numpy(librosa.load(ref, sr=24000)[0][:240000])
        for t in range(6):
            torch.manual_seed(500 + t)
            copy = dict(reference_audio=y, reference_sample_rate=24000, reference_text=said) if engine == "higgs" else {}
            w = m.generate_speech(j["higgs"], tok, **copy,
                                  max_new_tokens=int(25 * (len(j["text"].split()) / 1.4 + 5)), temperature=.8, top_k=50)
            sf.write(f"{out}/{i}.{engine}{t}.wav", w.numpy(), 24000); log(engine, t, f"{len(w) / 24000:.1f} s")
    else:
        import librosa
        from transformers import AutoProcessor, DiaForConditionalGeneration
        repo = "nari-labs/Dia-1.6B-0626"
        proc, m = AutoProcessor.from_pretrained(repo), DiaForConditionalGeneration.from_pretrained(repo, dtype=torch.float32).eval()
        y = librosa.load(ref, sr=44100)[0][:441000]
        for t in range(6):
            x = proc(text=[f"[S1] {said} [S1] {j['dia']} [S1]"], audio=[y], padding=True, return_tensors="pt")
            n = proc.get_audio_prompt_len(x["decoder_attention_mask"])
            torch.manual_seed(500 + t)
            with torch.inference_mode():
                o = m.generate(**x, max_new_tokens=int(86 * (len(j["dia"].split()) / 1.8 + 3.5)), guidance_scale=3.0, temperature=1.8, top_p=.9, top_k=45, do_sample=True)
            proc.save_audio(proc.batch_decode(o, audio_prompt_len=n), f"{out}/{i}.dia{t}.wav"); log(engine, t)


def convert(i, refs, out):
    import soundfile as sf
    from chatterbox.vc import ChatterboxVC
    m = ChatterboxVC.from_pretrained("cpu")
    m.set_target_voice(f"{refs}/{line(i)['who']}.wav")
    for p in sorted(glob.glob(f"{out}/{i}.*.wav")):
        y = m.generate(p)
        sf.write(p[:-4] + "vc.wav", y.squeeze().numpy(), m.sr); log("converted", p)


def movement(p):
    import librosa, numpy as np
    y = librosa.load(p, sr=16000)[0]
    f = librosa.pyin(y, fmin=70, fmax=700, sr=16000, frame_length=1024, hop_length=256)[0]
    f = f[~np.isnan(f)]
    r = librosa.feature.rms(y=y)[0]
    r = 20 * np.log10(r[r > r.max() * .03])
    span = lambda v, a, b: round(float(np.percentile(v, b) - np.percentile(v, a)), 1)
    return {"pitch": span(12 * np.log2(f), 10, 90) if len(f) > 9 else 0, "loud": span(r, 10, 95), "hz": round(float(np.median(f))) if len(f) else 0}


def judge(i, refs, out):
    from ears import Ears, closeness
    from mos import mos
    from who import Who
    ears, who, j, rows = Ears(), Who(), line(i), []
    for p in sorted(glob.glob(f"{out}/{i}.*.wav")):
        try:
            got = ears.hear(p)
            rows.append({"take": os.path.basename(p)[:-4], "words": round(max(closeness(j["text"], got), closeness(j["dia"].split(") ")[-1], got)), 2), "ovr": round(float(mos(p)[2]), 2),
                         "same": round(float(who.same(f"{refs}/{j['who']}.wav", p)), 2), **movement(p), "heard": got[:80]})
        except Exception as e:
            rows.append({"take": os.path.basename(p)[:-4], "error": repr(e)[:120]})
        log(json.dumps(rows[-1]))
    json.dump(rows, open(f"{out}/{i}.json", "w"), indent=1)


if __name__ == "__main__":
    {"make": make, "convert": convert, "judge": judge}[sys.argv[1]](*sys.argv[2:])
