"""Turn raw downloads into aligned face crops with a manifest.

Every source goes through the same detector, the same alignment and the same
encoder. Crops are appended to one blob per source, because reading 200k loose
files from a hard disk is far slower than training on them.

Progress is saved as it goes: run the same command again after an interruption.

Usage:  python -m deepfake_detector.extract [source ...] [--workers 4]
Output: data/faces/<source>.bin   concatenated JPEG crops
        data/faces/<source>.parquet  offset, length, label, split, generator...
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import pickle
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .faces import eye_distance, largest_face_crop
from .paths import FACES, RAW
from .splits import HELD_OUT, UnionFind, celebv_splits, hash_split, youtube_id

FRAMES_TRAIN, FRAMES_EVAL = 12, 16
# The two big photo sets hold over 100,000 similar pictures each; this share is plenty.
DFF_ONE_IN, GAN_TRAIN = 3, 24_000


@dataclass(frozen=True)
class Item:
    """One image or video to process."""

    kind: str       # "video", "file", "zip" or "bytes"
    path: str       # file, or archive for kind "zip"
    label: int      # 1 = fake
    domain: str     # real and fake crops of one domain share their origin
    generator: str  # "real" or the method that made the fake
    split: str
    group: str      # person / pair; never crosses splits
    media: str      # unique name of the image or video
    frames: int = 1
    member: str = ""
    data: bytes = b""


def _decode(buf: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


def video_frames(path: str, count: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `count` frames spread evenly over a video, read in one pass."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(np.linspace(0, max(total - 1, 0), min(count, max(total, 1))).round().astype(int).tolist())
    index = 0
    while want:
        if not cap.grab():
            break
        if index in want:
            ok, frame = cap.retrieve()
            want.discard(index)
            if ok:
                yield index, frame
        index += 1
    cap.release()


_zips: dict[str, zipfile.ZipFile] = {}


def _images(item: Item) -> Iterable[tuple[int, np.ndarray]]:
    if item.kind == "video":
        yield from video_frames(item.path, item.frames)
        return
    if item.kind == "zip":
        zf = _zips.get(item.path) or _zips.setdefault(item.path, zipfile.ZipFile(item.path))
        buf = zf.read(item.member)
    else:
        buf = item.data or Path(item.path).read_bytes()
    img = _decode(buf)
    if img is not None:
        yield 0, img


def process(item: Item) -> list[tuple[int, bytes, float]]:
    cv2.setNumThreads(1)
    out = []
    try:
        for index, img in _images(item):
            found = largest_face_crop(img)
            if found is None:
                continue
            crop, face = found
            ok, buf = cv2.imencode(
                ".jpg", crop,
                [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
            )
            out.append((index, buf.tobytes(), eye_distance(face)))
    except Exception as exc:
        print(f"  skipped {item.media}: {type(exc).__name__}: {exc}", flush=True)
    return out


# --------------------------------------------------------------------------
# Sources


def _split(generator: str, base: str) -> str:
    return "unseen" if generator in HELD_OUT else base


def celebvhq() -> Iterator[Item]:
    split_of, person_of = celebv_splits(RAW)
    for path in sorted((RAW / "celebvhq" / "train").glob("*.mp4")):
        yt = youtube_id(path.name)
        split = split_of[yt]
        yield Item("video", str(path), 0, "celebv", "real", split, person_of[yt], path.stem,
                   FRAMES_TRAIN if split == "train" else FRAMES_EVAL)


def thb() -> Iterator[Item]:
    split_of, person_of = celebv_splits(RAW)
    root = RAW / "thb" / "fake"
    for path in sorted(root.glob("*/*/*.mp4")):
        if path.parts[-3] == "additional_dataset":
            gen = path.parent.name.lower().replace("-", "")
            yield Item("video", str(path), 1, "celebv", gen, _split(gen, "test"), f"thb-extra:{path.stem}",
                       f"{gen}/{path.stem}", FRAMES_EVAL)
            continue
        gen, published = path.parts[-3].lower(), path.parent.name
        yt = youtube_id(path.stem.split("--")[1])
        # A training fake whose driving speaker also appears in val/test is moved
        # there when it is "val"/"test" for everyone else, never the other way.
        split = min(published, split_of[yt], key={"test": 0, "val": 1, "train": 2}.get)
        yield Item("video", str(path), 1, "celebv", gen, _split(gen, split), person_of[yt], path.stem,
                   FRAMES_TRAIN if split == "train" and gen not in HELD_OUT else FRAMES_EVAL)


def dff() -> Iterator[Item]:
    kinds = {"wiki": ("real", 0), "insight": ("insightface", 1), "text2img": ("sd_text2img", 1),
             "inpainting": ("sd_inpaint", 1)}
    for name, (gen, label) in kinds.items():
        archive = RAW / "dff" / f"{name}.zip"
        with zipfile.ZipFile(archive) as zf:
            members = sorted(m for m in zf.namelist() if m.lower().endswith((".jpg", ".png", ".jpeg")))
        for m in members:
            stem = Path(m).stem  # 10049200_1891-09-16_1958: IMDB-WIKI person id first
            if zlib.crc32(stem.encode()) % DFF_ONE_IN:
                continue  # by name, so that a photo and its fakes stay together
            person = "wiki:" + stem.split("_")[0]
            split = _split(gen, hash_split(person))
            if split == "unseen" and hash_split(person) == "train":
                continue  # unseen fakes of people whose real photos are in train
            yield Item("zip", str(archive), label, "wiki", gen, split, person, f"{name}/{stem}", member=m)


def deepguard() -> Iterator[Item]:
    root = RAW / "deepguard"
    with (root / "metadata.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    people = UnionFind()  # a face can be the source of one swap and the target of another
    for row in rows:
        people.union(row["source_identity"], row["target_face"])
    for row in rows:
        person = "ffhq:" + people.find(row["target_face"])
        split = hash_split(person)
        for key, label, gen in (("real_file", 0, "real"), ("fake_file", 1, "inswapper")):
            yield Item("file", str(root / row[key]), label, "deepguard", gen, split, person, row[key])


def gan() -> Iterator[Item]:
    for path in sorted((RAW / "gan" / "data").glob("*.parquet")):
        split = "test" if path.name.startswith("test") else None
        n = 0
        limit = 6000 if split else GAN_TRAIN // 4
        for batch in pq.ParquetFile(path).iter_batches(50, columns=["image", "label"]):
            if n >= limit:
                break
            for row in batch.to_pylist():
                media = f"{path.stem}/{n}"
                n += 1
                s = split or ("val" if hash_split(media) == "val" else "train")
                yield Item("bytes", "", int(row["label"]), "ffhq", "stylegan" if row["label"] else "real",
                           s, media, media, data=row["image"]["bytes"])


def xswap() -> Iterator[Item]:
    for path in sorted((RAW / "xswap" / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(64, columns=["filename", "image"]):
            for row in batch.to_pylist():
                name = row["filename"]
                yield Item("bytes", "", 1, "xswap", "xswap", "unseen", f"xswap:{name}", name, data=bytes(row["image"]))


SOURCES = {"celebvhq": celebvhq, "thb": thb, "dff": dff, "deepguard": deepguard, "gan": gan, "xswap": xswap}


# --------------------------------------------------------------------------


def _chunks(items: Iterable[Item], n: int) -> Iterator[list[Item]]:
    it = iter(items)
    while chunk := list(islice(it, n)):
        yield chunk


def run(name: str, pool: ProcessPoolExecutor, limit: int | None = None) -> None:
    FACES.mkdir(parents=True, exist_ok=True)
    blob, table = FACES / f"{name}.bin", FACES / f"{name}.parquet"
    state_file, partial = FACES / f"{name}.state", blob.with_suffix(".tmp")
    rows: list[dict] = []
    seen = missed = offset = 0
    if state_file.exists() and partial.exists():
        rows, seen, missed, offset = pickle.loads(state_file.read_bytes())
        print(f"[{name}] continuing after {seen} items", flush=True)
    items = islice(SOURCES[name](), seen, limit)
    with io.open(partial, "r+b" if seen else "wb") as fh:
        fh.truncate(offset)
        fh.seek(offset)
        for chunk in _chunks(items, 256):
            for item, crops in zip(chunk, pool.map(process, chunk, chunksize=4)):
                seen += 1
                missed += not crops
                for index, buf, eyes in crops:
                    fh.write(buf)
                    rows.append({"offset": offset, "length": len(buf), "label": item.label, "domain": item.domain,
                                 "generator": item.generator, "split": item.split, "group": item.group,
                                 "media": item.media, "frame": index, "eye_distance": eyes,
                                 "is_video": item.kind == "video"})
                    offset += len(buf)
            fh.flush()
            state_file.with_suffix(".new").write_bytes(pickle.dumps((rows, seen, missed, offset)))
            state_file.with_suffix(".new").replace(state_file)
            print(f"[{name}] {seen} items, {len(rows)} crops, {missed} without a usable face", flush=True)
    os.replace(partial, blob)
    pq.write_table(pa.Table.from_pylist(rows), table)
    state_file.unlink(missing_ok=True)
    for key, count in sorted(Counter((r["split"], r["generator"]) for r in rows).items()):
        print(f"    {key[0]:7s} {key[1]:18s} {count}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of: {', '.join(SOURCES)} (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="only the first N items, for a quick check")
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.names or SOURCES:
            if (FACES / f"{name}.parquet").exists() and not args.names:
                print(f"[{name}] is complete; name it to extract it again", flush=True)
                continue
            run(name, pool, args.limit)


if __name__ == "__main__":
    main()
