"""Higgs TTS 3 (Boson AI) on an ordinary 16 GB machine without a graphics card.

Free for creators' own monetised videos as long as each caption clearly credits it (its licence, section II-A).
This is Boson's checkpoint with a small transformers loader; that loader's code was read before pinning this revision.
"""
import re

REPO, REV = "multimodalart/higgs-audio-v3-tts-4b-transformers", "30f01593ee6a12efa586c92455afe4b76e45095d"
NAMES = [(r"^tied\.embedding\.text_embedding\.", "model.embed_tokens."), (r"^tied\.embedding\.modality_embeddings\.0\.embedding\.", "audio_embedding."), (r"^body\.", "model.")]


def fill(m, path):
    """Read the weights one at a time and keep the big layers as whole numbers: a third of the memory, several times faster."""
    import torch
    from safetensors import safe_open
    from torch.ao.nn.quantized.dynamic import Linear
    from torch.ao.quantization import per_channel_dynamic_qconfig
    want = set(dict(m.named_parameters())) - {"audio_head.weight"}
    with safe_open(path, "pt") as f:
        for key in f.keys():
            name = key
            for a, b in NAMES:
                name = re.sub(a, b, name)
            if name not in want:
                continue                                     # the codec's own weights: loaded separately
            want.remove(name)
            v = f.get_tensor(key).float()
            owner, leaf = m.get_submodule(name.rpartition(".")[0]), name.rpartition(".")[2]
            if type(owner) is torch.nn.Linear:
                big = torch.nn.Linear(v.shape[1], v.shape[0], bias=False, device="meta")
                big.weight = torch.nn.Parameter(v, requires_grad=False)
                big.qconfig = per_channel_dynamic_qconfig
                parent, _, child = name.rpartition(".")[0].rpartition(".")
                setattr(m.get_submodule(parent), child, Linear.from_float(big))
            else:
                setattr(owner, leaf, torch.nn.Parameter(v, requires_grad=False))
    assert not want, f"missing weights: {sorted(want)[:5]}"
    m.audio_head.weight = m.audio_embedding.weight
    m.model.rotary_emb = type(m.model.rotary_emb)(m.config.get_text_config())
    return m.eval()


def load():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    kind = get_class_from_dynamic_module("modeling_higgs_multimodal_qwen3.HiggsMultimodalQwen3ForConditionalGeneration", REPO, revision=REV)
    cfg = AutoConfig.from_pretrained(REPO, revision=REV, trust_remote_code=True)
    with torch.device("meta"):
        m = kind(cfg)
    return fill(m, hf_hub_download(REPO, "model.safetensors", revision=REV)), AutoTokenizer.from_pretrained(REPO, revision=REV, trust_remote_code=True)
