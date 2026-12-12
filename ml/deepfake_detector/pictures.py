"""Data for the whole-picture expert: generated pictures and video frames.

The benchmark's real photos are 512 px JPEGs of about 45 kB while its fakes are
up to 1056 px and 2 MB, so fakes are first brought to the same size and
quality (`match_real`). After that both classes are treated alike.

Splits are by content: a photo, the pictures generated from its caption and the
edits made of it stay together. Fakes by held-out generators whose content was
used in training are dropped.
"""
from __future__ import annotations

import zipfile
import zlib
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from . import augment
from .clips import CLIPS
from .faces import resample
from .paths import RAW
from .splits import hash_split
from .synthetic import GRID, INPUT, SHORT_EDGE, view

HELD_OUT = {"flux2", "gpt_image2", "nano_banana2", "edit_flux2_klein", "edit_gpt_image2", "edit_nano_banana2"}
BREADTH = 300  # pictures per class and old source, see `breadth`
COLUMNS = ["path", "offset", "length", "label", "domain", "generator", "split", "group", "media"]
Row = namedtuple("Row", COLUMNS)


def rows_of(df: pd.DataFrame) -> list[Row]:
    """Plain tuples: Windows cannot send the ones of DataFrame.itertuples to worker processes."""
    return [Row(*r) for r in df[COLUMNS].itertuples(index=False, name=None)]


def rng_for(name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()))


def stills() -> pd.DataFrame:
    """DailyBench: photos, pictures generated from their captions, and AI edits."""
    rows, seen = [], set()
    for path in sorted((RAW / "aiimage").glob("*/*/*.jpg")):
        gen, kind = path.parts[-3], path.parts[-2]
        label, content = int(kind == "fake"), path.stem.split("_")[0]
        split = hash_split("pic:" + content, val=0.15, test=0.35)
        if label and gen in HELD_OUT:
            if split == "train":
                continue
            split = "unseen"
        if not label:
            if content in seen:  # the same photo is the source for several generators
                continue
            seen.add(content)
        rows.append({"path": str(path), "offset": -1, "length": 0, "label": label, "domain": "picture",
                     "generator": gen if label else "real", "split": split, "group": content,
                     "media": f"{gen}/{kind}/{path.stem}"})
    return pd.DataFrame(rows)


def video_frames(raw_files: bool = False) -> pd.DataFrame:
    """Frames of the equalised clips, or of the files as published."""
    df = pd.read_parquet(CLIPS / "frames.parquet")
    df = df[(df["variant"] < 0) == raw_files]
    return df.assign(path=str(CLIPS / "frames.bin"), domain="video")[COLUMNS]


def breadth() -> pd.DataFrame:
    """Older generators that are not trained on here, to notice forgetting.

    StyleGAN faces against FFHQ, and Stable Diffusion portraits against
    IMDB-WIKI photos. Written once to data/breadth, then read like any picture.
    """
    out = RAW.parent / "breadth"
    if not (out / "done").exists():
        for kind in ("ffhq/real", "ffhq/stylegan", "wiki/real", "wiki/sd_text2img"):
            (out / kind).mkdir(parents=True, exist_ok=True)
        count = {0: 0, 1: 0}
        for path in sorted((RAW / "gan" / "data").glob("test*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(64, columns=["image", "label"]):
                for row in batch.to_pylist():
                    label = int(row["label"])
                    if count[label] < BREADTH:
                        (out / "ffhq" / ("stylegan" if label else "real") / f"{count[label]}.jpg").write_bytes(row["image"]["bytes"])
                        count[label] += 1
                if min(count.values()) >= BREADTH:
                    break
        for name, kind in (("wiki", "real"), ("text2img", "sd_text2img")):
            with zipfile.ZipFile(RAW / "dff" / f"{name}.zip") as zf:
                members = sorted(m for m in zf.namelist() if m.lower().endswith((".jpg", ".png")))
                for i, m in enumerate(members[:: len(members) // BREADTH][:BREADTH]):
                    (out / "wiki" / kind / f"{i}{Path(m).suffix}").write_bytes(zf.read(m))
        (out / "done").touch()
    rows = []
    for path in sorted(out.glob("*/*/*.*")):
        domain, gen = path.parts[-3], path.parts[-2]
        rows.append({"path": str(path), "offset": -1, "length": 0, "label": int(gen != "real"), "domain": domain,
                     "generator": gen, "split": "breadth", "group": path.stem, "media": f"{domain}/{gen}/{path.stem}"})
    return pd.DataFrame(rows)


def load(path: str, offset: int, length: int) -> np.ndarray:
    if offset >= 0:
        with open(path, "rb") as fh:
            fh.seek(offset)
            buf = fh.read(length)
    else:
        buf = Path(path).read_bytes()
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode {path}")
    return img


def shrink(img: np.ndarray, side: float) -> np.ndarray:
    scale = side / min(img.shape[:2])
    return img if scale >= 1 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def match_real(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Give a fake the size and the first JPEG pass that the real photos have."""
    return augment.jpeg(shrink(img, 512), rng.integers(68, 88))


def read_equalised(row, rng: np.random.Generator) -> np.ndarray:
    img = load(row.path, row.offset, row.length)
    return match_real(img, rng) if row.label and row.domain == "picture" else img


def repost(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """What an app does to an upload: smaller and compressed again. Used for evaluation."""
    return augment.jpeg(shrink(img, rng.uniform(360, 512)), rng.integers(65, 93))


def region(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """A random soft-edged blob covering part of a picture, 0..1."""
    cy, cx = rng.uniform(0.2, 0.8, 2) * (h, w)
    ry, rx = rng.uniform(0.15, 0.42, 2) * min(h, w)
    angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    wobble = rng.uniform(0.75, 1.25, 14)
    points = np.stack([cx + rx * wobble * np.cos(angles), cy + ry * wobble * np.sin(angles)], 1)
    mask = np.zeros((h, w), np.float32)
    cv2.fillPoly(mask, [points.round().astype(np.int32)], 1.0)
    return cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.6, 5))


def paste(base: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Put a region of one picture into another. Returns the picture and the mask."""
    h, w = base.shape[:2]
    scale = max(h / other.shape[0], w / other.shape[1])
    other = cv2.resize(other, (max(w, round(other.shape[1] * scale)), max(h, round(other.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)[:h, :w]
    mask = region(h, w, rng)
    return (base + (other.astype(np.float32) - base) * mask[..., None]).round().astype(np.uint8), mask


def random_view(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """`view` with a random zoom and crop, and the share of each patch that the mask covers."""
    h, w = img.shape[:2]
    s = min(h, w) / rng.uniform(INPUT + 4, SHORT_EDGE * 1.25)
    ox, oy = rng.uniform(0, w / s - INPUT), rng.uniform(0, h / s - INPUT)
    inv = np.array([[s, 0, (ox + 0.5) * s - 0.5], [0, s, (oy + 0.5) * s - 0.5]])
    out = resample(img, inv, INPUT, INPUT, cv2.BORDER_REPLICATE)
    cover = cv2.warpAffine(cv2.resize(mask, (w, h)), inv, (INPUT, INPUT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    cover = cv2.resize(cover, (GRID, GRID), interpolation=cv2.INTER_AREA)
    return (out[:, ::-1], cover[:, ::-1]) if rng.random() < 0.5 else (out, cover)


def damage(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random re-uploads, the same for both classes."""
    if rng.random() < 0.6:
        img = shrink(img, rng.uniform(220, 512))
    if rng.random() < 0.3:
        img = augment.colour(img, rng, 0.6)
    r = rng.random()
    if r < 0.1:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.3))
    elif r < 0.2:
        img = augment.noise(img, rng.uniform(1, 6), rng)
    elif r < 0.3:
        img = augment.sharpen(img, rng.uniform(0.2, 0.8))
    for _ in range(rng.choice([0, 1, 1, 2])):
        q = rng.integers(40, 98)
        img = augment.jpeg(img, q) if rng.random() < 0.75 else augment.webp(img, q)
    return img


def to_input(img_bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img_bgr[..., ::-1].transpose(2, 0, 1))


class TrainPictures(Dataset):
    """Draws real and fake evenly, then evenly over domains and generators.

    A third of each class are collages. Generated regions pasted into a photo
    teach the patch output where a picture is fake; photo regions pasted into
    another photo stay "real", so the seam alone is never the answer.
    """

    def __init__(self, df: pd.DataFrame, draws: int):
        self.draws, self.epoch = draws, 0
        self.pools: dict[int, list[list]] = {}
        for label in (0, 1):
            part = df[df["label"] == label]
            self.pools[label] = [rows_of(g) for _, g in part.groupby(["domain", "generator"])]

    def __len__(self) -> int:
        return self.draws

    def __getitem__(self, key: int):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(key)
        label = int(rng.integers(2))
        img = self._draw(label, rng)
        mask = np.full(img.shape[:2], float(label), np.float32)
        if rng.random() < 1 / 3:
            img, mask = paste(self._draw(0, rng), img, rng)
            mask *= label
        img, cover = random_view(damage(img, rng), mask, rng)
        return torch.from_numpy(to_input(img)), label, torch.from_numpy(cover.ravel().copy())

    def _draw(self, label: int, rng: np.random.Generator) -> np.ndarray:
        pools = self.pools[label]
        pool = pools[rng.integers(len(pools))]
        return read_equalised(pool[rng.integers(len(pool))], rng)


class Collages(Dataset):
    """A fixed set of photos with a generated region, to measure the map. Yields picture and patch cover."""

    def __init__(self, df: pd.DataFrame, n: int = 300):
        self.real = rows_of(df[df["label"] == 0])
        fakes = df[df["label"] == 1].sample(frac=1, random_state=0)
        self.fake = rows_of(fakes.groupby("generator").head(-(-n // fakes["generator"].nunique())))[:n]

    def __len__(self) -> int:
        return len(self.fake)

    def __getitem__(self, i: int):
        cv2.setNumThreads(1)
        rng = rng_for(f"collage:{self.fake[i].media}:{i}")
        base = read_equalised(self.real[rng.integers(len(self.real))], rng)
        img, mask = paste(base, read_equalised(self.fake[i], rng), rng)
        cover = cv2.resize(view(cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))[..., 0], (GRID, GRID),
                           interpolation=cv2.INTER_AREA)
        return torch.from_numpy(to_input(view(repost(img, rng)))), torch.from_numpy(cover.ravel() / np.float32(255))


class EvalPictures(Dataset):
    """Each picture once. `change` is applied after both classes were equalised."""

    def __init__(self, df: pd.DataFrame, change=repost):
        self.rows, self.change = rows_of(df), change

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        cv2.setNumThreads(1)
        row = self.rows[i]
        rng = rng_for(f"{row.media}:{row.offset}")
        img = read_equalised(row, rng)
        return torch.from_numpy(to_input(view(self.change(img, rng) if self.change else img)))
