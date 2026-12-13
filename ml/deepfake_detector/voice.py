"""The voice expert: is this speech synthetic or cloned?

Built on XLS-R 300M, a speech network trained on 128 languages. Its first
layers are kept and the rest is cut off: Pascu et al. (arXiv 2606.30780) found
7 of the 24 layers to be better on unknown voices than all of them, and a web
page cannot load 1.2 GB. Two starting points, both Apache 2.0:

  tuned   wasitaigeneratedcom/ai-voice-detector-small, already trained on fakes
  base    facebook/wav2vec2-xls-r-300m, never trained on fakes

Input: 4 seconds at 16 kHz, mono, any loudness. Output: one logit, > 0 = fake.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .paths import ROOT

RATE = 16_000
WINDOW = 4 * RATE
DIM, HEADS = 1024, 16
FOLDER = ROOT / "models" / "voice"
START = {"tuned": ("wasitaigeneratedcom/ai-voice-detector-small", "model.safetensors", "ssl."),
         "base": ("facebook/wav2vec2-xls-r-300m", "pytorch_model.bin", "wav2vec2.")}


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.q, self.k, self.v, self.out = (nn.Linear(DIM, DIM) for _ in range(4))
        self.up, self.down = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        y = self.norm1(x)
        q, k, v = (f(y).view(b, t, HEADS, DIM // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, DIM)
        x = x + self.out(y)
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Backbone(nn.Module):
    """wav2vec 2.0 in its "stable layer norm" form, up to a chosen depth."""

    def __init__(self, depth: int):
        super().__init__()
        shape = zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2))
        self.convs = nn.ModuleList(nn.Conv1d(512 if i else 1, 512, k, s) for i, (k, s) in enumerate(shape))
        self.norms = nn.ModuleList(nn.LayerNorm(512) for _ in self.convs)
        self.norm, self.project = nn.LayerNorm(512), nn.Linear(512, DIM)
        self.position = nn.Conv1d(DIM, DIM, 128, padding=64, groups=16)
        self.layers = nn.ModuleList(Layer() for _ in range(depth))

    def forward(self, wave: torch.Tensor) -> list[torch.Tensor]:
        """The input of every layer and the output of the last, each [batch, time, 1024]."""
        x = (wave - wave.mean(1, keepdim=True)) / (wave.std(1, keepdim=True) + 1e-7)
        x = x[:, None]
        for conv, norm in zip(self.convs, self.norms):
            x = F.gelu(norm(conv(x).transpose(1, 2)).transpose(1, 2))
        x = self.project(self.norm(x.transpose(1, 2)))
        states = [x + F.gelu(self.position(x.transpose(1, 2))[:, :, :-1]).transpose(1, 2)]
        for layer in self.layers:
            states.append(layer(states[-1]))
        return states


def _names(depth: int) -> dict[str, str]:
    """Our parameter names -> the names used by the transformers library."""
    out = {"norm": "feature_projection.layer_norm", "project": "feature_projection.projection"}
    for i in range(7):
        out[f"convs.{i}"] = f"feature_extractor.conv_layers.{i}.conv"
        out[f"norms.{i}"] = f"feature_extractor.conv_layers.{i}.layer_norm"
    inside = {"norm1": "layer_norm", "norm2": "final_layer_norm", "q": "attention.q_proj", "k": "attention.k_proj",
              "v": "attention.v_proj", "out": "attention.out_proj", "up": "feed_forward.intermediate_dense",
              "down": "feed_forward.output_dense"}
    for i in range(depth):
        out |= {f"layers.{i}.{a}": f"encoder.layers.{i}.{b}" for a, b in inside.items()}
    return {f"{a}.{p}": f"{b}.{p}" for a, b in out.items() for p in ("weight", "bias")}


def _read_safetensors(path: Path, wanted: set[str]) -> dict[str, torch.Tensor]:
    """Only the tensors asked for, so that an incomplete download of the first layers is enough for a test."""
    with path.open("rb") as fh:
        head = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        base, out = fh.tell(), {}
        for name in wanted & head.keys():
            start, end = head[name]["data_offsets"]
            fh.seek(base + start)
            out[name] = torch.frombuffer(bytearray(fh.read(end - start)), dtype=torch.float32).view(head[name]["shape"])
    return out


def load_start(depth: int, start: str = "tuned", path: Path | None = None) -> Backbone:
    repo, file, prefix = START[start]
    if path is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo, file, local_dir=FOLDER / start))
    names = {k: prefix + v for k, v in _names(depth).items()}
    position = prefix + "encoder.pos_conv_embed.conv."
    parts = {"safetensors": ("parametrizations.weight.original0", "parametrizations.weight.original1"), "bin": ("weight_g", "weight_v")}
    g, v = (position + p for p in parts[path.suffix[1:]])
    if path.suffix == ".safetensors":
        raw = _read_safetensors(path, {*names.values(), g, v, position + "bias"})
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {k: raw[v_].float().clone() for k, v_ in names.items()}
    state["position.weight"] = raw[g] * raw[v] / raw[v].norm(dim=(0, 1), keepdim=True)  # undo weight normalisation
    state["position.bias"] = raw[position + "bias"].clone()
    net = Backbone(depth)
    net.load_state_dict(state)
    return net


class VoiceNet(nn.Module):
    def __init__(self, depth: int, backbone: Backbone | None = None, hidden: int = 256):
        super().__init__()
        self.depth = depth
        self.backbone = backbone or Backbone(depth)
        self.mix = nn.Parameter(torch.zeros(depth + 1))  # how much each layer counts
        self.norms = nn.ModuleList(nn.LayerNorm(DIM) for _ in range(depth + 1))
        self.project = nn.Linear(DIM, hidden)
        self.attend = nn.Sequential(nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        share = self.mix.softmax(0)
        x = sum(w * norm(s) for w, norm, s in zip(share, self.norms, self.backbone(wave)))
        x = F.gelu(self.project(x))
        when = self.attend(x).softmax(1)
        mean = (when * x).sum(1)
        spread = ((when * x * x).sum(1) - mean * mean).clamp(min=1e-5).sqrt()
        return self.head(torch.cat([mean, spread], 1))[:, 0]


def windows(wave: np.ndarray, most: int = 12) -> np.ndarray:
    """Evenly spread windows over a recording; a short one is repeated. web/src/lib/voice.js mirrors this."""
    if len(wave) < WINDOW:
        wave = np.tile(wave, -(-WINDOW // max(1, len(wave))))[:WINDOW]
    n = min(most, 1 + -(-(len(wave) - WINDOW) // (WINDOW // 2)))
    starts = np.round(np.linspace(0, len(wave) - WINDOW, n)).astype(int)
    return np.stack([wave[s : s + WINDOW] for s in starts])
