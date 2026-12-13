"""Does every Nano Banana picture carry the same faint pattern, as reverse-SynthID claims?

Our own test, no code or template of that project. For each frequency, average
the phase over many pictures of one generator. A fixed pattern survives the
average, picture content does not. Then score pictures that were not averaged.

The score is a z value: about normal(0, 1) if the phases are unrelated.

Fairness: all pictures are 1024 x 1024 (cut, never enlarged, except the 512 px
real photos) and get the same last JPEG pass. Pictures sharing a source are
never both in the template and in the scored half. Frequencies of the 8 x 8
JPEG grid and the image border are left out. The same is done for GPT Image 2,
meant as a control; but OpenAI uses SynthID too since 2026, so it is not one.

Usage:  python ml/studies/synthid_pattern.py        (CPU, about 15 minutes)
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy import fft

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "aiimage"
N = 1024
GROUPS = {
    "nano_banana2": ["nano_banana2/fake", "edit_nano_banana2/fake"],
    "gpt_image2": ["gpt_image2/fake", "edit_gpt_image2/fake"],
    "qwen_image": ["qwen_image/fake"],
    "real": ["flux/real", "edit_nano_banana2/real"],
}
CHANGES = {"as made": None, "JPEG 75": "jpeg", "halved and back": "half"}

fy = np.abs(np.fft.fftfreq(N, 1 / N))[:, None]
fx = np.arange(N // 2 + 1)[None]
RADIUS = np.hypot(fy, fx)
near_grid = lambda f: np.minimum(f % 128, 128 - f % 128) <= 1
USE = (fy > 2) & (fx > 2) & ~near_grid(fy) & ~near_grid(fx) & (RADIUS < 512)
BANDS = {"all": USE, "low": USE & (RADIUS < 40), "middle": USE & (RADIUS >= 40) & (RADIUS < 160), "high": USE & (RADIUS >= 160)}


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def picture(path: Path, change: str | None = None) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if min(img.shape[:2]) == 512 and "real" in path.parts:
        img = cv2.resize(img, (N, N), interpolation=cv2.INTER_CUBIC)
    elif min(img.shape[:2]) < N:
        return None
    img = jpeg(img[:N, :N], 92)
    if change == "jpeg":
        img = jpeg(img, 75)
    elif change == "half":
        img = cv2.resize(jpeg(cv2.resize(img, (N // 2, N // 2), interpolation=cv2.INTER_AREA), 90), (N, N), interpolation=cv2.INTER_CUBIC)
    return img


def phases(img: np.ndarray) -> np.ndarray:
    """Unit phasors per channel (B, G, R)."""
    f = fft.rfft2(img.astype(np.float32).transpose(2, 0, 1), workers=2)
    return (f / (np.abs(f) + 1e-6)).astype(np.complex64)


def fold(path: Path) -> int:
    return zlib.crc32(path.stem.split("_")[0].encode()) % 2


class Template:
    def __init__(self):
        self.sum, self.n = np.zeros((3, N, N // 2 + 1), np.complex64), 0

    def add(self, u: np.ndarray) -> None:
        self.sum += u
        self.n += 1

    def ready(self) -> None:
        mean = self.sum / self.n
        strength = np.abs(mean)
        gain = np.sqrt(np.maximum(strength**2 - 3 / self.n, 0))  # what chance alone gives is worth nothing
        self.strength, self.w = strength, mean / np.maximum(strength, 1e-6) * gain

    def score(self, u: np.ndarray) -> dict[str, float]:
        agree = (u * self.w.conj()).real
        power = np.abs(self.w) ** 2 / 2
        out = {b: float(agree[:, m].sum() / np.sqrt(power[:, m].sum() + 1e-9)) for b, m in BANDS.items()}
        return out


def auc(pos, neg) -> float:
    order = np.argsort(np.argsort(np.r_[neg, pos], kind="stable"))
    return float((order[len(neg):].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    cv2.setNumThreads(1)
    files = {g: [p for f in folders for p in sorted((RAW / f).glob("*.jpg"))] for g, folders in GROUPS.items()}
    files["real"] = list({p.stem: p for p in files["real"]}.values())[:500]
    made = {(g, k): Template() for g in ("nano_banana2", "gpt_image2") for k in (0, 1)}
    for (g, k), t in made.items():
        for p in files[g]:
            if fold(p) == k and (img := picture(p)) is not None:
                t.add(phases(img))
        t.ready()
        print(f"template {g} half {k}: {t.n} pictures, usable frequencies above 5x chance: "
              f"{[int((t.strength[c][USE] > 5 / np.sqrt(t.n)).sum()) for c in range(3)]} (B, G, R), strongest {t.strength[:, USE].max():.2f}", flush=True)
    rows = []
    for name, change in CHANGES.items():
        for g, paths in files.items():
            for p in paths:
                if (img := picture(p, change)) is None:
                    continue
                u = phases(img)
                for t in ("nano_banana2", "gpt_image2"):
                    rows.append({"change": name, "group": g, "kind": p.parts[-3], "file": p.name, "template": t,
                                 **made[t, 1 - fold(p)].score(u)})
        print(f"scored: {name}", flush=True)
        for t in ("nano_banana2", "gpt_image2"):
            for b in BANDS:
                s = {g: np.array([r[b] for r in rows if (r["change"], r["template"], r["group"]) == (name, t, g)]) for g in files}
                others = np.concatenate([v for g, v in s.items() if g != t])
                limit = np.sort(others)[-1 - len(others) // 200]  # at most 0.5 % false alarms
                print(f"  {t:12} {b:6} AUC {auc(s[t], others):.3f}  found {np.mean(s[t] > limit):.1%} at 0.5 % false alarms   median z "
                      + "  ".join(f"{g} {np.median(v):.1f}" for g, v in s.items()) + f"   n {[len(v) for v in s.values()]}", flush=True)
    out = ROOT / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "synthid_scores.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    sys.exit(main())
