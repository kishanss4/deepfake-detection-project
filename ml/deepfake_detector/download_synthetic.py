"""Sample AI-generated images and videos out of very large remote archives.

AIGVDBench alone is 378 GB. Zip files keep their index at the end, so single
members can be read over HTTP range requests and only the sample is transferred.

  aivideo   AIGVDBench (CC BY 4.0)    real clips + 29 video generators
  aiimage   DailyBench (Apache 2.0)   real / fake pairs, 2025-26 generators,
                                      and real photos with one object replaced

Both are stored as data/raw/<name>/<generator>/<real|fake>/<content id>.<ext>.
The content id is shared by all versions of one prompt or photo; splits use it.

Usage:  python -m deepfake_detector.download_synthetic [aivideo|aiimage ...]
"""
from __future__ import annotations

import argparse
import hashlib
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem

from .paths import RAW

VIDEO = "datasets/AIGVDBench/AIGVDBench/AIGVDBench/"
IMAGE = "datasets/WhiteJiangzz/DailyBench/"

# archive -> (generator name, files per class)
VIDEO_PLAN = {
    "Real/Real": ("real", 600),
    **{f"ClosedSource/{a}": (g, 50) for a, g in {
        "Gen2": "gen2", "Gen3": "gen3", "Jimeng": "jimeng", "Luma": "luma", "Opensora": "opensora_closed",
        "causvid_24fps": "causvid", "pika": "pika", "vidu": "vidu",
        "Sora": "sora", "kling": "kling", "wan": "wan"}.items()},
    **{f"OpenSource/T2V/{a}": (g, 80) for a, g in {
        "AccVideo": "accvideo", "AnimateDiff": "animatediff", "Cogvideox1.5": "cogvideox15", "EasyAnimate": "easyanimate",
        "HunyuanVideo": "hunyuanvideo", "IPOC": "ipoc", "LTX": "ltx", "Open-Sora": "opensora", "Pyramid-Flow": "pyramidflow",
        "RepVideo": "repvideo", "VideoCrafter": "videocrafter", "Wan2.1": "wan21"}.items()},
    **{f"OpenSource/I2V/{a}": (g, 50) for a, g in {
        "EasyAnimate": "easyanimate_i2v", "LTX": "ltx_i2v", "Pyramid-Flow": "pyramidflow_i2v",
        "VideoCrafter": "videocrafter_i2v"}.items()},
}
IMAGE_PLAN = {
    "FakeBench/FLUX": ("flux", 400), "FakeBench/FLUX2": ("flux2", 400), "FakeBench/GPT-Image2": ("gpt_image2", 274),
    "FakeBench/NanoBanana2": ("nano_banana2", 245), "FakeBench/Qwen-Image-2512": ("qwen_image", 400),
    "FakeBench/SD35": ("sd35", 400), "FakeBench/ZImage": ("z_image", 400),
    "ManipulationBench/FLUX2-klein": ("edit_flux2_klein", 250), "ManipulationBench/GPT-Image2": ("edit_gpt_image2", 250),
    "ManipulationBench/NanoBanana2": ("edit_nano_banana2", 250),
    "ManipulationBench/Qwen-Image-Edit-2511": ("edit_qwen_image", 250),
}


def order(text: str) -> str:
    """A fixed pseudo-random order, so a rerun picks the same files."""
    return hashlib.sha256(text.encode()).hexdigest()


def content_id(member: str) -> str:
    """'FLUX/1_fake/015/00423.jpg' -> '015-00423'; 'videos/abc.mp4' -> 'abc'."""
    parts = member.split("/")
    stem = parts[-1].rsplit(".", 1)[0]
    return f"{parts[-2]}-{stem}" if parts[-2:-1] and parts[-2].isdigit() else stem


def sample(remote: str, dest: Path, per_class: int) -> tuple[int, int]:
    """Fetch per_class files of each class present in one remote archive."""
    fs = HfFileSystem()
    done = size = 0
    for attempt in range(6):
        try:
            with fs.open(remote, "rb", block_size=2**18) as fh, zipfile.ZipFile(fh) as zf:
                classes: dict[str, list[str]] = {}
                for m in zf.namelist():
                    if m.lower().endswith((".mp4", ".jpg", ".png", ".webp")):
                        kind = "real" if "/0_real/" in m or remote.endswith("/Real.zip") else "fake"
                        classes.setdefault(kind, []).append(m)
                done = size = 0
                wanted = []
                for kind, members in classes.items():
                    (dest / kind).mkdir(parents=True, exist_ok=True)
                    picked = sorted(members, key=lambda m: order(content_id(m)))[:per_class]
                    wanted += [(i, kind, m) for i, m in enumerate(picked)]
                for _, kind, m in sorted(wanted):  # alternate classes: a partial sample is still balanced
                    out = dest / kind / f"{content_id(m)}.{m.rsplit('.', 1)[-1].lower()}"
                    if not out.exists():
                        part = out.with_suffix(".part")
                        part.write_bytes(zf.read(m))
                        part.replace(out)
                    done, size = done + 1, size + out.stat().st_size
                return done, size
        except Exception as exc:
            print(f"  {dest.name}: {type(exc).__name__}, retrying", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"gave up on {remote}")


def fetch(name: str, threads: int) -> None:
    base, plan = {"aivideo": (VIDEO, VIDEO_PLAN), "aiimage": (IMAGE, IMAGE_PLAN)}[name]

    def one(entry):
        archive, (gen, count) = entry
        t = time.time()
        n, size = sample(f"{base}{archive}.zip", RAW / name / gen, count)
        print(f"[{name}] {gen}: {n} files, {size / 1e6:.0f} MB in {time.time() - t:.0f}s", flush=True)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, plan.items()))
    print(f"[{name}] done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", choices=["aivideo", "aiimage", []], default=["aiimage", "aivideo"])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    for name in args.names:
        fetch(name, args.threads)


if __name__ == "__main__":
    main()
