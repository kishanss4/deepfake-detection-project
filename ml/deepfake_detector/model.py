"""The classifier: an ImageNet-pretrained backbone with one logit on top."""
from __future__ import annotations

import timm
import torch
from torch import nn

INPUT_SIZE = 224  # centre crop of the 256 px aligned face


class DeepfakeNet(nn.Module):
    """Takes RGB in 0..255 (N, 3, H, W) and returns one logit per face; > 0 is fake.

    Normalisation is part of the network, so no caller can get it wrong.
    """

    def __init__(self, backbone: str, pretrained: bool = True, dropout: float = 0.3, drop_path: float = 0.1):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=1, drop_rate=dropout, drop_path_rate=drop_path
        )
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1) * 255, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.mean) / self.std).squeeze(1)


def load(checkpoint: str, device: str = "cpu") -> DeepfakeNet:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = DeepfakeNet(state["backbone"], pretrained=False)
    net.load_state_dict(state["model"])
    return net.eval().to(device)
