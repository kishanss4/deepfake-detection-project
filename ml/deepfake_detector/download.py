"""Download the training and evaluation data from Hugging Face.

Only datasets that are published openly (no signed access form) are used:

  thb        TalkingHeadBench (MIT)          talking-head fakes, 8 generators
  celebvhq   CelebV-HQ clips (CC BY 4.0)     real videos with speaker ids
  dff        DeepFakeFace (OpenRAIL)         real photos + swap / SD fakes
  deepguard  DeepGuard (MIT)                 paired inswapper_128 face swaps
  gan        140k Real and Fake Faces (CC)   FFHQ photos + StyleGAN faces
  xswap      bitmind/face-swap (Apache 2.0)  never trained on, only tested on

Usage:  python -m deepfake_detector.download [name ...]
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile

from huggingface_hub import snapshot_download

from .paths import RAW

SOURCES: dict[str, dict] = {
    "thb": {
        "repo": "luchaoqi/TalkingHeadBench",
        "patterns": ["fake/**/*.mp4", "real/*.json", "README.md"],
    },
    "celebvhq": {
        "repo": "noakraicer/ID-LoRA-CelebVHQ",
        "patterns": ["train/*", "README.md"],
    },
    "deepguard": {"repo": "Sowaiba01/Deepfake", "patterns": ["*"]},
    "xswap": {"repo": "bitmind/face-swap", "patterns": ["data/*.parquet", "README.md"]},
    "gan": {
        "repo": "RajuFace/140k-Real-and-Fake-Faces",
        "patterns": [
            "data/train-00000-of-00006.parquet",
            "data/train-00003-of-00006.parquet",
            "data/train-00005-of-00006.parquet",
            "data/test-00000-of-00002.parquet",
            "README.md",
        ],
    },
    "dff": {"repo": "OpenRL/DeepFakeFace", "patterns": ["*.zip", "README.md"]},
}


def fetch(name: str, retries: int = 8) -> None:
    src = SOURCES[name]
    dest = RAW / name
    for attempt in range(1, retries + 1):
        try:
            snapshot_download(
                src["repo"],
                repo_type="dataset",
                allow_patterns=src["patterns"],
                local_dir=dest,
                max_workers=4,
            )
            break
        except Exception as exc:  # network errors and rate limits: resume
            if attempt == retries:
                raise
            wait = min(300, 20 * attempt)
            print(f"[{name}] attempt {attempt} failed ({type(exc).__name__}); retry in {wait}s", flush=True)
            time.sleep(wait)
    for archive in dest.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            bad = zf.testzip() if archive.stat().st_size < 50_000_000 else None
            if bad:
                raise RuntimeError(f"corrupt archive {archive}: {bad}")
    print(f"[{name}] done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of: {', '.join(SOURCES)} (default: all)")
    args = ap.parse_args()
    for name in args.names or SOURCES:
        if name not in SOURCES:
            sys.exit(f"unknown dataset {name!r}; choose from {', '.join(SOURCES)}")
        fetch(name)


if __name__ == "__main__":
    main()
