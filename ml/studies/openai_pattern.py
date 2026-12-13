"""Can a small template find GPT Image 2 pictures without accusing real photos?

Follow-up of synthid_pattern.py. Keeps only frequencies that stand out clearly
in the template half, so that the template would fit into a web page. Scores
every real photo we have and every other generator with enough pixels.

Usage:  python ml/studies/openai_pattern.py        (CPU, about 15 minutes)
"""
from __future__ import annotations

import cv2
import numpy as np
from synthid_pattern import N, RAW, USE, Template, fold, jpeg, phases

CLEAR = 6.0  # times the strength that chance gives; 1.5 million frequencies are looked at


def square(path) -> np.ndarray | None:
    """The picture at N x N: cut if larger, enlarged if it is a 512 px photo, otherwise not used."""
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if img.shape[:2] == (512, 512):
        return cv2.resize(img, (N, N), interpolation=cv2.INTER_CUBIC)
    return img[:N, :N] if min(img.shape[:2]) >= N else None


def resized(img, side, q):
    small = jpeg(cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA), q)
    return cv2.resize(small, (N, N), interpolation=cv2.INTER_CUBIC)


CHANGES = {
    "JPEG 92": lambda x: jpeg(x, 92),
    "JPEG 50": lambda x: jpeg(x, 50),
    "JPEG 30": lambda x: jpeg(x, 30),
    "to 720 px, JPEG 80": lambda x: resized(x, 720, 80),
    "to 384 px, JPEG 80": lambda x: resized(x, 384, 80),
    "noise": lambda x: jpeg(np.clip(x + np.random.default_rng(0).normal(0, 8, x.shape), 0, 255).astype(np.uint8), 92),
    "moved by 8 px": lambda x: jpeg(np.roll(x, 8, 1), 92),
    "border of 5 % cut off": lambda x: jpeg(cv2.resize(x[51:-51, 51:-51], (N, N), interpolation=cv2.INTER_CUBIC), 92),
}


class Small:
    def __init__(self, t: Template):
        keep = USE & (t.strength.max(0) > CLEAR / np.sqrt(t.n))
        self.at, self.w = np.nonzero(keep), (t.sum / t.n)[:, keep]
        self.scale = np.sqrt((np.abs(self.w) ** 2).sum() / 2)

    def score(self, u: np.ndarray) -> float:
        return float((u[:, self.at[0], self.at[1]] * self.w.conj()).real.sum() / self.scale)


def main() -> None:
    cv2.setNumThreads(1)
    own = [p for f in ("gpt_image2", "edit_gpt_image2") for p in sorted((RAW / f / "fake").glob("*.jpg"))]
    small = {}
    for k in (0, 1):
        t = Template()
        for p in own:
            if fold(p) == k and (img := square(p)) is not None:
                t.add(phases(jpeg(img, 92)))
        t.ready()
        small[k] = Small(t)
        print(f"half {k}: {t.n} pictures, {len(small[k].at[0])} frequencies kept", flush=True)
    score = lambda p, change: None if (img := square(p)) is None else small[1 - fold(p)].score(phases(change(img)))

    real = list({p.stem: p for p in sorted(RAW.glob("*/real/*.jpg"))}.values())
    others = [p for p in sorted(RAW.glob("*/fake/*.jpg")) if "gpt_image2" not in p.parts[-3]]
    z_real = np.array([score(p, CHANGES["JPEG 92"]) for p in real])
    pairs = [(p.parts[-3], z) for p in others if (z := score(p, CHANGES["JPEG 92"])) is not None]
    z_other = np.array([z for _, z in pairs])
    print(f"real photos {len(z_real)}: mean {z_real.mean():.2f} sd {z_real.std():.2f} highest {z_real.max():.1f}")
    print(f"other generators {len(z_other)}: mean {z_other.mean():.2f} sd {z_other.std():.2f} highest {z_other.max():.1f}")
    for g in sorted({g for g, _ in pairs}):
        v = np.array([z for h, z in pairs if h == g])
        print(f"    {g:20} {len(v):4} mean {v.mean():5.2f} highest {v.max():5.1f}")
    for name, change in CHANGES.items():
        z = {g: np.array([s for p in own if p.parts[-3] == g and (s := score(p, change)) is not None]) for g in ("gpt_image2", "edit_gpt_image2")}
        print(f"{name:24}" + "   ".join(f"{g} n {len(v)} median {np.median(v):5.1f} above 8: {np.mean(v > 8):.1%}" for g, v in z.items()), flush=True)


if __name__ == "__main__":
    main()
