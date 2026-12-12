"""Cut the video sample into comparable clips and cache 16 frames of each.

The raw files give the answer away: real clips are 1080p at 30 fps, generated
ones mostly 8 to 24 fps at 192 to 768 px, each with its own encoder. So every
real clip borrows length, frame rate and size from a randomly picked generator,
and both classes then go through the same H.264 encode. What is left to learn is
what is in the pictures.

Frames are sampled like web/src/lib/frames.js (sampleTimes): 8 moments, and at
each one two frames 0.12 s apart.

Progress is saved as it goes: run the same command again after an interruption.

Usage:  python -m deepfake_detector.clips [--workers 3]
Output: data/clips/frames.bin, data/clips/frames.parquet (one row per frame)
"""
from __future__ import annotations

import argparse
import io
import pickle
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from .paths import ROOT, RAW
from .splits import hash_split

CLIPS = ROOT / "data" / "clips"
MOMENTS, PAIR_GAP = 8, 0.12

# Whole families are held out: AccVideo is distilled from HunyuanVideo, CausVid from Wan.
HELD_OUT = {"sora", "kling", "gen3", "hunyuanvideo", "accvideo", "wan", "wan21", "causvid"}

# Typical (seconds, frames per second, short side) of each generator's files.
PROFILES = [
    (1.4, 24, 544), (1.6, 10, 512), (5.3, 24, 352), (2.1, 16, 480), (6.1, 8, 384), (4.0, 24, 768), (10.7, 24, 768),
    (6.1, 8, 480), (12.0, 8, 720), (5.1, 24, 1024), (4.0, 24, 512), (5.0, 24, 752), (1.5, 24, 192), (5.4, 24, 576),
    (3.0, 24, 720), (3.7, 24, 384), (5.0, 30, 480), (1.6, 10, 320), (5.0, 24, 720), (5.1, 16, 480),
]


@dataclass(frozen=True)
class Clip:
    path: str
    generator: str
    label: int
    split: str
    group: str
    variant: int  # 0.. = cut and re-encoded differently each time; -1 = the file as published

    @property
    def media(self) -> str:
        return f"{self.generator}/{Path(self.path).stem}#{self.variant}"


def sample_times(duration: float) -> np.ndarray:
    gap = min(PAIR_GAP, duration / (MOMENTS * 2))
    middles = (np.arange(MOMENTS) + 0.5) * duration / MOMENTS
    return np.clip(np.stack([middles - gap / 2, middles + gap / 2], 1).ravel(), 0, duration)


def read(path: str, start: float = 0, length: float = 1e9, max_side: int = 1080) -> tuple[list[np.ndarray], np.ndarray]:
    """Frames (BGR, short side at most max_side) and their times, for a stretch of the video."""
    frames, times = [], []
    with av.open(path) as box:
        stream = box.streams.video[0]
        stream.thread_type = "AUTO"
        zero = None
        for frame in box.decode(stream):
            t = float(frame.time or 0)
            zero = t if zero is None else zero
            t -= zero
            if t < start:
                continue
            if t > start + length:
                break
            w, h = frame.width, frame.height
            scale = min(1, max_side / min(w, h))
            frames.append(frame.to_ndarray(format="bgr24", width=round(w * scale), height=round(h * scale),
                                           interpolation="AREA" if scale < 1 else "BILINEAR"))
            times.append(t - start)
    return frames, np.array(times)


def encode(frames: list[np.ndarray], fps: float, crf: int) -> list[np.ndarray]:
    """Once through H.264 and back."""
    h, w = frames[0].shape[:2]
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as box:
        stream = box.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        stream.width, stream.height, stream.pix_fmt = w // 2 * 2, h // 2 * 2, "yuv420p"
        stream.options = {"crf": str(crf), "preset": "veryfast"}
        for f in frames:
            box.mux(stream.encode(av.VideoFrame.from_ndarray(f[: h // 2 * 2, : w // 2 * 2].copy(), format="bgr24")))
        box.mux(stream.encode())
    buf.seek(0)
    with av.open(buf) as box:
        return [f.to_ndarray(format="bgr24") for f in box.decode(video=0)]


def duration_of(path: str) -> float:
    with av.open(path) as box:
        return float(box.duration or 0) / av.time_base


def process(clip: Clip) -> list[tuple[float, bytes]]:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(zlib.crc32(clip.media.encode()))
    try:
        if clip.variant < 0:
            frames, times = read(clip.path, length=12)
        else:
            total = duration_of(clip.path)
            length, fps, side = PROFILES[rng.integers(len(PROFILES))]
            if clip.label:  # keeps its own frame rate and size, loses a little of each end
                length, fps, side = total, None, 1080
            length = min(length * rng.uniform(0.75, 1), total)
            frames, times = read(clip.path, rng.uniform(0, total - length), length, side)
            if fps is None:
                fps = (len(times) - 1) / max(times[-1] - times[0], 1e-3)
            else:
                wanted = np.arange(0, times[-1], 1 / fps)
                frames = [frames[int(np.abs(times - t).argmin())] for t in wanted]
            scale = rng.uniform(0.7, 1)
            frames = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in frames]
            frames = encode(frames, fps, int(rng.integers(18, 33)))
            times = np.arange(len(frames)) / fps
        out = []
        # A browser shows the last frame that has started, hence searchsorted and not the nearest.
        for t in sample_times(times[-1] + (times[-1] - times[-2])):
            frame = frames[max(0, int(np.searchsorted(times, t + 1e-6, side="right")) - 1)]
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.append((float(t), buf.tobytes()))
        return out
    except Exception as exc:
        print(f"  skipped {clip.media}: {type(exc).__name__}: {exc}", flush=True)
        return []


def clips() -> list[Clip]:
    out = []
    for path in sorted((RAW / "aivideo").glob("*/*/*.mp4")):
        gen, kind = path.parts[-3], path.parts[-2]
        label = int(kind == "fake")
        group = path.stem[:11] if len(path.stem) > 11 else f"prompt-{path.stem}"  # YouTube id, or prompt number
        split = hash_split("clip:" + group, val=0.15, test=0.35)
        if gen in HELD_OUT:
            if split == "train":
                continue  # the same prompt was seen in training, as another generator's fake
            split = "unseen"
        for variant in range({"train": 1 if label else 4}.get(split, 1)):
            out.append(Clip(str(path), gen if label else "real", label, split, group, variant))
        if split in ("test", "unseen"):
            out.append(Clip(str(path), gen if label else "real", label, split, group, -1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    CLIPS.mkdir(parents=True, exist_ok=True)
    todo = clips()
    if args.limit:
        todo = todo[:: max(1, len(todo) // args.limit)]
    partial, state = CLIPS / "frames.tmp", CLIPS / "frames.state"
    rows, done, offset = [], 0, 0
    if (CLIPS / "frames.parquet").exists() and not state.exists():
        return print("complete; delete data/clips to start over")
    if partial.exists() and state.exists():
        rows, done, offset = pickle.loads(state.read_bytes())
        print(f"continuing after {done} clips", flush=True)
    with ProcessPoolExecutor(args.workers) as pool, partial.open("r+b" if done else "wb") as fh:
        fh.truncate(offset)
        fh.seek(offset)
        def keep(clip: Clip, frames: list[tuple[float, bytes]]) -> None:
            nonlocal offset
            for index, (t, buf) in enumerate(frames):
                fh.write(buf)
                rows.append({"offset": offset, "length": len(buf), "label": clip.label, "generator": clip.generator,
                             "split": clip.split, "group": clip.group, "media": clip.media, "variant": clip.variant,
                             "index": index, "time": t})
                offset += len(buf)

        for start in range(done, len(todo), 48):  # in small groups, so finished clips do not pile up in memory
            group = todo[start : start + 48]
            for clip, frames in zip(group, pool.map(process, group)):
                keep(clip, frames)
            fh.flush()
            state.with_suffix(".new").write_bytes(pickle.dumps((rows, start + len(group), offset)))
            state.with_suffix(".new").replace(state)
            print(f"{start + len(group)}/{len(todo)} clips, {offset / 1e6:.0f} MB", flush=True)
        have = {r["media"] for r in rows}
        for clip in [c for c in todo if c.media not in have]:  # mostly out of memory: again, one at a time
            print(f"second try: {clip.media}", flush=True)
            keep(clip, process(clip))
    (CLIPS / "frames.tmp").replace(CLIPS / "frames.bin")
    df = pd.DataFrame(rows)
    df.to_parquet(CLIPS / "frames.parquet")
    state.unlink()
    for key, count in sorted(Counter((r.split, r.generator, r.variant < 0) for r in df[df["index"] == 0].itertuples()).items()):
        print("   ", *key, count)


if __name__ == "__main__":
    main()
