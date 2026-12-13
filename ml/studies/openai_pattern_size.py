"""How many frequencies does the GPT Image 2 template need? Brightness only, one ring of frequencies.

Usage:  python ml/studies/openai_pattern_size.py
"""
from __future__ import annotations

import cv2
import numpy as np
from openai_pattern import CHANGES, square
from scipy import fft
from synthid_pattern import N, RADIUS, RAW, USE, fold, jpeg

RING = USE & (RADIUS > 60) & (RADIUS < 280)
SIZES = (300, 1000, 3000, 10_000, 30_000)
LIMIT = 5.0  # standard deviations of unrelated pictures: one false alarm in 3.5 million, if normal


def ring(img: np.ndarray) -> np.ndarray:
    f = fft.rfft2(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), workers=2)[RING]
    return (f / (np.abs(f) + 1e-6)).astype(np.complex64)


def main() -> None:
    cv2.setNumThreads(1)
    own = [p for f in ("gpt_image2", "edit_gpt_image2") for p in sorted((RAW / f / "fake").glob("*.jpg"))]
    base = {p: ring(jpeg(img, 92)) for p in own if (img := square(p)) is not None}
    weights = {}
    for k in (0, 1):
        mean = np.mean([u for p, u in base.items() if fold(p) == k], 0)
        order = np.argsort(np.abs(mean))[::-1]
        for n in SIZES:
            w = np.zeros_like(mean)
            w[order[:n]] = mean[order[:n]]
            weights[k, n] = w.conj() / np.sqrt((np.abs(w) ** 2).sum() / 2)
    scores = lambda u, p: [float((u * weights[1 - fold(p), n]).real.sum()) for n in SIZES]

    real = list({p.stem: p for p in sorted(RAW.glob("*/real/*.jpg"))}.values())
    others = [p for p in sorted(RAW.glob("*/fake/*.jpg")) if "gpt_image2" not in p.parts[-3]]
    for name, group in (("real photos", real), ("other generators", others)):
        z = np.array([scores(ring(jpeg(img, 92)), p) for p in group if (img := square(p)) is not None])
        print(f"{name} {len(z)}")
        for i, n in enumerate(SIZES):
            print(f"   {n:6} frequencies: sd {z[:, i].std():.2f}  highest {z[:, i].max():.1f}  above {LIMIT}: {(z[:, i] > LIMIT).sum()}", flush=True)
    for name, change in CHANGES.items():
        z = np.array([scores(ring(change(square(p))), p) for p in base])
        print(f"{name:24}" + "  ".join(f"{n}: {np.mean(z[:, i] > LIMIT):.1%} (median {np.median(z[:, i]):.0f})" for i, n in enumerate(SIZES)), flush=True)


if __name__ == "__main__":
    main()
