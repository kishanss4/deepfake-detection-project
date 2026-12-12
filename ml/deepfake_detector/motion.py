"""Video expert: does this clip change over time the way filmed video does?

Reads the picture expert's embeddings of 16 frames (8 moments, two frames
0.12 s apart at each, see clips.py) and returns one logit per clip. It sees what
single frames cannot show: whether the two frames of a moment differ by motion
and sensor noise, or by a generator redrawing its textures.

Usage:  python -m deepfake_detector.motion embed --picture pic1
        python -m deepfake_detector.motion train --name motion1
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .clips import CLIPS, MOMENTS
from .paths import RUNS
from .pictures import damage, load, repost, rng_for, to_input
from .synthetic import SyntheticNet, view

FRAMES, WIDTH = MOMENTS * 2, 384
TRAIN_COPIES = 3  # differently damaged copies of each training clip


class MotionNet(nn.Module):
    """(N, FRAMES, WIDTH) embeddings -> (N,) logits."""

    def __init__(self, dim: int = 96, depth: int = 2, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.mean, self.change = nn.Linear(WIDTH, dim), nn.Linear(WIDTH, dim)
        self.place = nn.Parameter(torch.zeros(1, MOMENTS, dim))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout, batch_first=True, norm_first=True, activation="gelu")
            for _ in range(depth))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        first, second = x[:, 0::2], x[:, 1::2]
        tokens = self.mean((first + second) / 2) + self.change((second - first).abs()) + self.place
        tokens = self.drop(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        return self.out(torch.cat([tokens.mean(1), tokens.amax(1)], 1)).squeeze(1)


# --------------------------------------------------------------------------
# Embeddings


class Frames(Dataset):
    """All frames of each clip, damaged in the same way within a clip."""

    def __init__(self, df: pd.DataFrame, copy: int):
        self.clips = [g.sort_values("index") for _, g in df.groupby("media", sort=True)]
        self.copy = copy

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> torch.Tensor:
        out = []
        for row in self.clips[i].itertuples():
            img = load(str(CLIPS / "frames.bin"), row.offset, row.length)
            rng = rng_for(f"{row.media}:{self.copy}")  # the same for every frame of the clip
            if row.variant >= 0:
                img = damage(img, rng) if self.copy else repost(img, rng)
            out.append(to_input(view(img)))
        return torch.from_numpy(np.stack(out))


@torch.inference_mode()
def embed(picture: str | None) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = SyntheticNet()
    if picture:
        net.load_state_dict(torch.load(RUNS / picture / "best.pt", map_location="cpu", weights_only=True)["model"])
    net.eval().to(device)
    df = pd.read_parquet(CLIPS / "frames.parquet")
    rows, embeddings = [], []
    for copy in range(TRAIN_COPIES + 1):
        data = Frames(df[df["split"] == "train"] if copy else df, copy)
        for n, x in enumerate(DataLoader(data, 1, num_workers=4)):
            logit, emb, _ = net(x[0].to(device).float())
            clip = data.clips[n].iloc[0]
            rows.append({k: clip[k] for k in ("media", "label", "generator", "split", "group", "variant")}
                        | {"copy": copy, "frame_logit": float(logit.mean())})
            embeddings.append(emb.cpu().numpy().astype(np.float16))
            if n % 200 == 0:
                print(f"copy {copy}: {n}/{len(data)}", flush=True)
    np.save(CLIPS / "embeddings.npy", np.stack(embeddings))
    pd.DataFrame(rows).to_parquet(CLIPS / "embeddings.parquet")


def load_embeddings() -> tuple[pd.DataFrame, np.ndarray]:
    return pd.read_parquet(CLIPS / "embeddings.parquet"), np.load(CLIPS / "embeddings.npy").astype(np.float32)


# --------------------------------------------------------------------------
# Training


def generator_auc(df: pd.DataFrame, logit: np.ndarray) -> float:
    """Mean over generators of the AUC against real clips."""
    df = df.assign(logit=logit)
    real = df.loc[df["label"] == 0, "logit"]
    return float(np.mean([
        roc_auc_score(np.r_[np.zeros(len(real)), np.ones(len(f))], np.r_[real, f["logit"]])
        for _, f in df[df["label"] == 1].groupby("generator")]))


def train(name: str, epochs: int, seeds: int) -> None:
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    df, x = load_embeddings()
    x = torch.from_numpy(x)
    tr = df.index[(df["split"] == "train") & (df["variant"] >= 0)].to_numpy()
    va = df.index[(df["split"] == "val") & (df["variant"] >= 0)].to_numpy()
    seen = df.loc[tr]
    weight = 1 / seen.groupby("generator")["label"].transform("size").to_numpy()
    weight[seen["label"].to_numpy() == 0] *= seen["generator"].nunique() - 1  # both classes equal
    y = torch.from_numpy(df["label"].to_numpy()).float()
    base = generator_auc(df.loc[va], df.loc[va, "frame_logit"].to_numpy())
    print(f"frames alone, mean of 16 logits: val AUC {base:.4f}")
    best = (0.0, None)
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = MotionNet()
        opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=0.1)
        draws = torch.Generator().manual_seed(seed)
        steps = epochs * len(tr) // 64
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = 5e-4 * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
            pick = tr[torch.multinomial(torch.from_numpy(weight), 64, True, generator=draws).numpy()]
            batch = x[pick]
            if torch.rand((), generator=draws) < 0.5:
                batch = batch.flip(1)  # played backwards
            batch = batch + 0.03 * batch.std() * torch.randn(batch.shape, generator=draws)
            net.train()
            loss = F.binary_cross_entropy_with_logits(net(batch), y[pick] * 0.94 + 0.03)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if (step + 1) % 200 == 0 or step + 1 == steps:
                net.eval()
                with torch.inference_mode():
                    auc = generator_auc(df.loc[va], net(x[va]).numpy())
                print(f"seed {seed} step {step + 1}/{steps} loss {loss.item():.3f} val AUC {auc:.4f}", flush=True)
                if auc > best[0]:
                    best = (auc, {k: v.clone() for k, v in net.state_dict().items()})
    torch.save({"model": best[1], "val": best[0], "frames_alone": base}, out / "best.pt")
    (out / "log.json").write_text(json.dumps({"val": best[0], "frames_alone": base}))
    print(f"best val AUC {best[0]:.4f} (frames alone {base:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="task", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--picture", help="run name of the picture expert; the published weights if left out")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    embed(args.picture) if args.task == "embed" else train(args.name, args.epochs, args.seeds)


if __name__ == "__main__":
    main()
