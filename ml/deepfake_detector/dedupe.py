"""Find training images that also appear in val / test / unseen.

Splitting by person only works where names are known. FFHQ photos, for one, turn
up in two of the datasets under different file names. This compares perceptual
hashes of all crops and lists the training media to drop in
data/faces/excluded.txt, which load_manifest() honours.

Usage:  python -m deepfake_detector.dedupe
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .dataset import Shards, load_manifest
from .paths import FACES

HASH = 16       # 16 x 16 difference hash = 256 bits
MAX_BITS = 20   # unrelated aligned faces differ in ~60 bits or more


def dhash(img: np.ndarray) -> np.ndarray:
    grey = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (HASH + 1, HASH), interpolation=cv2.INTER_AREA)
    return np.packbits(grey[:, 1:] > grey[:, :-1])


def _hash_many(args) -> np.ndarray:
    shards, idx = args
    cv2.setNumThreads(1)
    return np.stack([dhash(shards.read(int(i))) for i in idx])


def hash_all(df, workers: int = 6) -> np.ndarray:
    shards = Shards(df)
    parts = np.array_split(np.arange(len(df)), max(1, len(df) // 2000))
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_hash_many, [(shards, p) for p in parts])))


def main() -> None:
    (FACES / "excluded.txt").unlink(missing_ok=True)
    df = load_manifest()
    df = df.drop_duplicates("media").reset_index(drop=True)  # one frame per video is enough
    codes = hash_all(df).view(np.uint64)
    train = np.flatnonzero(df["split"] == "train")
    held = np.flatnonzero(df["split"] != "train")
    banned = []
    for start in range(0, len(train), 256):
        idx = train[start : start + 256]
        dist = np.bitwise_count(codes[idx, None, :] ^ codes[None, held, :]).sum(-1)
        banned.extend(idx[dist.min(1) <= MAX_BITS])
    hits = df.loc[banned]
    (FACES / "excluded.txt").write_text("\n".join(sorted(hits["media"])), encoding="utf-8")
    print(f"{len(train)} training media checked against {len(held)} held-out media; {len(hits)} dropped")
    print(hits.groupby(["domain", "generator"]).size().to_string() if len(hits) else "")


if __name__ == "__main__":
    main()
