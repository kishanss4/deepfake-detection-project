"""Whole-picture expert: was this image, or video frame, made by a generator?

A ViT-S/16 at 384 px, starting from MIT-licensed weights fine-tuned for this
task on 131 synthetic sources:
  Thermostatic/community-forensics-low-quality-detector-2026-08
  <- OwensLab/commfor-model-384 (Park & Owens, "Community Forensics", CVPR 2025)

web/src/lib/synthetic.js mirrors `view` so the browser sees the same pixels.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from safetensors.torch import load_file
from torch import nn

from .faces import resample
from .paths import ROOT

REPO = "https://huggingface.co/Thermostatic/community-forensics-low-quality-detector-2026-08/resolve/main/"
WEIGHTS = ROOT / "models" / "aigen" / "lowq_model.safetensors"
SHORT_EDGE, INPUT = 440, 384
GRID = 24  # patches per side


def fetch_weights() -> Path:
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        part = WEIGHTS.with_suffix(".part")
        urllib.request.urlretrieve(REPO + "model.safetensors", part)
        part.replace(WEIGHTS)
    return WEIGHTS


def view(image_bgr: np.ndarray) -> np.ndarray:
    """Short edge to SHORT_EDGE, then the centre INPUT x INPUT, in one warp."""
    h, w = image_bgr.shape[:2]
    s = min(h, w) / SHORT_EDGE
    ox, oy = (w / s - INPUT) / 2, (h / s - INPUT) / 2
    inv = np.array([[s, 0, (ox + 0.5) * s - 0.5], [0, s, (oy + 0.5) * s - 0.5]])
    return resample(image_bgr, inv, INPUT, INPUT, cv2.BORDER_REPLICATE)


class SyntheticNet(nn.Module):
    """RGB 0..255 (N, 3, 384, 384) -> logit (N), embedding (N, 384), map (N, GRID * GRID).

    The map holds one logit per 16 px patch: was this spot generated?
    """

    def __init__(self, weights: Path | None = None):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255, persistent=False)
        state = load_file(weights or fetch_weights())
        prefix = next(k for k in state if k.endswith("cls_token"))[: -len("cls_token")]
        self.vit.load_state_dict({k.removeprefix(prefix): v for k, v in state.items()})
        self.patch = nn.Linear(self.vit.embed_dim, 1)  # trained by tune_synthetic.py

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.vit.forward_features((x - self.mean) / self.std)
        emb = self.vit.forward_head(tokens, pre_logits=True)
        return self.vit.head(emb).squeeze(1), emb, self.patch(tokens[:, 1:]).squeeze(2)
