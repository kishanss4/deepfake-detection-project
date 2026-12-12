"""Collect everything the training needs into one folder for a private Kaggle data set.

Usage:  python ml/cloud/pack.py      (from the repository root; needs about 13 GB free)

Big files are hard links, so they take no extra space. Code goes into code.pack,
pictures and start weights into pictures.pack: zip files under a name that Kaggle
does not unpack. After a change of code only, run it with --code-only.
"""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "kaggle" / "dataset"


def code() -> list[Path]:
    files = sorted((ROOT / "ml" / "deepfake_detector").glob("*.py")) + [ROOT / "ml" / "cloud" / "train_on_kaggle.py"]
    return files + sorted(p for p in (ROOT / "ml" / "assets").rglob("*") if p.is_file())


def pictures() -> list[Path]:
    files = sorted((ROOT / "data" / "raw" / "aiimage").glob("*/*/*.jpg"))
    files += sorted(p for p in (ROOT / "data" / "breadth").rglob("*") if p.is_file())
    return files + [ROOT / "models" / "aigen" / "lowq_model.safetensors"]


def pack(name: str, files: list[Path]) -> None:
    part = OUT.parent / f"{name}.part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zf:
        for path in files:
            zf.write(path, path.relative_to(ROOT).as_posix())
    part.replace(OUT / f"{name}.pack")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in ("clips", "faces"):
        for src in sorted((ROOT / "data" / folder).glob("*")):
            if src.suffix not in (".bin", ".parquet") or src.stem == "embeddings":
                continue
            dst = OUT / f"{folder}__{src.name}"
            dst.unlink(missing_ok=True)
            os.link(src, dst)
    pack("code", code())
    if "--code-only" not in sys.argv:
        pack("pictures", pictures())
    for path in sorted(OUT.iterdir()):
        print(f"{path.stat().st_size / 1e6:9.1f} MB  {path.name}")
    print(f"{sum(p.stat().st_size for p in OUT.iterdir()) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
