"""Datasets over the face shards written by extract.py."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from .augment import cutout, degrade, self_blend
from .model import INPUT_SIZE
from .paths import FACES

# How often each origin is drawn. Real and fake are always 50/50 *within* an
# origin, so knowing where a crop came from says nothing about its label.
DOMAIN_WEIGHTS = {"celebv": 0.38, "wiki": 0.32, "ffhq": 0.16, "deepguard": 0.14}
SELF_BLEND_SHARE = 0.4  # share of fakes that are synthesised from a real crop


def load_manifest(splits: list[str] | None = None, folder: Path = FACES) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.parquet")):
        df = pd.read_parquet(path)
        df["source"] = path.stem
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no face shards in {folder}; run deepfake_detector.extract first")
    df = pd.concat(frames, ignore_index=True)
    excluded = folder / "excluded.txt"  # cross-split near-duplicates, see dedupe.py
    if excluded.exists():
        banned = set(excluded.read_text(encoding="utf-8").splitlines())
        df = df[~((df["split"] == "train") & df["media"].isin(banned))]
    if splits:
        df = df[df["split"].isin(splits)]
    return df.reset_index(drop=True)


class Shards:
    """Random access to JPEG crops; memory maps open lazily in each worker."""

    def __init__(self, df: pd.DataFrame, folder: Path = FACES):
        self.folder = folder
        self.names = sorted(df["source"].unique())
        self.source = df["source"].map({n: i for i, n in enumerate(self.names)}).to_numpy(np.int8)
        self.offset = df["offset"].to_numpy(np.int64)
        self.length = df["length"].to_numpy(np.int32)
        self._maps: dict[int, np.memmap] = {}

    def __getstate__(self):
        return {**self.__dict__, "_maps": {}}

    def read(self, i: int) -> np.ndarray:
        s = int(self.source[i])
        if s not in self._maps:
            self._maps[s] = np.memmap(self.folder / f"{self.names[s]}.bin", np.uint8, "r")
        o = self.offset[i]
        return cv2.imdecode(np.asarray(self._maps[s][o : o + self.length[i]]), cv2.IMREAD_COLOR)


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(bgr[..., ::-1].transpose(2, 0, 1).copy())


def centre_crop(img: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    o = (img.shape[0] - size) // 2
    return img[o : o + size, o : o + size]


class TrainFaces(Dataset):
    """Endless balanced sampling: origin -> label -> generator -> media -> frame."""

    def __init__(self, df: pd.DataFrame, seed: int = 0, self_blend_share: float = SELF_BLEND_SHARE):
        self.shards, self.seed = Shards(df), seed
        self.self_blend_share = self_blend_share
        self.tree: dict[str, dict[str, list[np.ndarray]]] = {}
        for (domain, gen), part in df.groupby(["domain", "generator"]):
            frames = [g.to_numpy() for g in part.groupby("media").indices.values()]
            base = part.index.to_numpy()
            self.tree.setdefault(domain, {})[gen] = [base[f] for f in frames]
        self.domains = [d for d in DOMAIN_WEIGHTS if "real" in self.tree.get(d, {})]
        w = np.array([DOMAIN_WEIGHTS[d] for d in self.domains])
        self.weights = w / w.sum()

    def __getitem__(self, i: int) -> tuple[torch.Tensor, float]:
        cv2.setNumThreads(1)
        rng = np.random.default_rng([self.seed, i])
        gens = self.tree[str(rng.choice(self.domains, p=self.weights))]
        fakes = [g for g in gens if g != "real"]
        fake = bool(i % 2)
        blend = fake and (not fakes or rng.random() < self.self_blend_share)
        gen = "real" if blend or not fake else fakes[rng.integers(len(fakes))]
        media = gens[gen][rng.integers(len(gens[gen]))]
        img = self.shards.read(int(media[rng.integers(len(media))]))
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
        if blend:
            img = self_blend(img, rng)
        img = degrade(img, rng)
        if rng.random() < 0.2:
            img = cutout(img, rng)
        y, x = rng.integers(0, img.shape[0] - INPUT_SIZE + 1, 2)
        return to_tensor(img[y : y + INPUT_SIZE, x : x + INPUT_SIZE]), float(fake)


class Draws(Sampler):
    """Draw numbers for one epoch. Numbering continues across epochs, so every
    epoch is new data and a resumed run sees exactly what it would have seen."""

    def __init__(self, per_epoch: int):
        self.per_epoch, self.epoch = per_epoch, 0

    def __len__(self) -> int:
        return self.per_epoch

    def __iter__(self):
        start = self.epoch * self.per_epoch
        return iter(range(start, start + self.per_epoch))


class EvalFaces(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.shards, self.transform = Shards(df), transform

    def __len__(self) -> int:
        return len(self.shards.offset)

    def __getitem__(self, i: int) -> torch.Tensor:
        cv2.setNumThreads(1)
        img = self.shards.read(i)
        if self.transform:
            img = self.transform(img, np.random.default_rng(i))
        return to_tensor(centre_crop(img))
