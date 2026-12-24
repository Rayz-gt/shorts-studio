"""Higgs TTS 3 (Boson AI) on an ordinary 16 GB machine without a graphics card.

Free for creators' own monetised videos as long as each caption clearly credits it (its licence, section II-A).
This is Boson's checkpoint with a small transformers loader; that loader's code was read before pinning this revision.
"""
import re

import torch
from torch.ao.nn.quantized.dynamic import Linear
from torch.ao.quantization import per_channel_dynamic_qconfig

REPO, REV = "multimodalart/higgs-audio-v3-tts-4b-transformers", "30f01593ee6a12efa586c92455afe4b76e45095d"
NAMES = [(r"^tied\.embedding\.text_embedding\.", "model.embed_tokens."), (r"^tied\.embedding\.modality_embeddings\.0\.embedding\.", "audio_embedding."), (r"^body\.", "model.")]


class Light(torch.nn.Module):
    """A layer kept as 8-bit whole numbers. The few loudest inputs are worked out exactly, on the side: squeezing them into
    the same 256 steps as the rest rounds everything else away (about 11% error instead of 1%), and the voice falls apart."""

    def __init__(self, weight, loudest=16):
        super().__init__()
        big = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        big.weight = torch.nn.Parameter(weight, requires_grad=False)
        big.qconfig = per_channel_dynamic_qconfig
        self.rest, self.loudest = Linear.from_float(big), loudest
        self.step = (weight.abs().amax(1) / 127).clamp(min=1e-9)
        self.columns = (weight / self.step[:, None]).round().to(torch.int8).T.contiguous()

    def forward(self, x):
        i = x.abs().reshape(-1, x.shape[-1]).amax(0).topk(min(self.loudest, x.shape[-1] // 2)).indices
        loud, x = x[..., i], x.clone()
        x[..., i] = 0
        return self.rest(x) + (loud @ self.columns[i].float()) * self.step


def fill(m, path):
    """Read the weights one at a time, big layers as Light ones, so it never needs more than the machine has."""
    from safetensors import safe_open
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
                parent, _, child = name.rpartition(".")[0].rpartition(".")
                setattr(m.get_submodule(parent), child, Light(v))
            else:
                setattr(owner, leaf, torch.nn.Parameter(v, requires_grad=False))
    assert not want, f"missing weights: {sorted(want)[:5]}"
    m.audio_head.weight = m.audio_embedding.weight
    m.model.rotary_emb = type(m.model.rotary_emb)(m.config.get_text_config())
    return m.eval()


def load():
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    kind = get_class_from_dynamic_module("modeling_higgs_multimodal_qwen3.HiggsMultimodalQwen3ForConditionalGeneration", REPO, revision=REV)
    cfg = AutoConfig.from_pretrained(REPO, revision=REV, trust_remote_code=True)
    with torch.device("meta"):
        m = kind(cfg)
    return fill(m, hf_hub_download(REPO, "model.safetensors", revision=REV)), AutoTokenizer.from_pretrained(REPO, revision=REV, trust_remote_code=True)
