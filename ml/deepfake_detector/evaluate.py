"""Score a checkpoint on data it never saw and write reports/face/.

Usage:  python -m deepfake_detector.evaluate runs/v1/best.pt

1. Calibrates on validation: a scale and an offset that turn logits into honest
   probabilities. The decision threshold is then fixed at 50 %.
2. Reports test (known generators, new people) and unseen (new generators).
3. Reruns both on degraded copies, as uploads are rarely pristine.
4. Hides the face and scores what is left. A detector that still "works" there
   has learnt the datasets and not the fakes; this should be close to 0.5.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from . import augment
from .dataset import EvalFaces, load_manifest
from .metrics import calibration_error, sigmoid, summary, to_media
from .model import load
from .paths import REPORTS
from .train import predict


def hide_face(img, rng):
    """Grey out everything inside (and a little around) the face outline."""
    mask = np.zeros(img.shape[:2], np.uint8)
    outline = np.vstack([augment._JAW, augment._FOREHEAD])
    outline = (outline - outline.mean(0)) * 1.12 + outline.mean(0)
    cv2.fillConvexPoly(mask, cv2.convexHull(outline.astype(np.float32)).astype(np.int32), 1)
    img = img.copy()
    img[mask > 0] = 127
    return img


CORRUPTIONS = {
    "jpeg_q50": lambda x, rng: augment.jpeg(x, 50),
    "jpeg_q30": lambda x, rng: augment.jpeg(x, 30),
    "half_resolution": lambda x, rng: cv2.resize(cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                                                 x.shape[1::-1], interpolation=cv2.INTER_LINEAR),
    "blur": lambda x, rng: cv2.GaussianBlur(x, (0, 0), 1.5),
    "noise": lambda x, rng: augment.noise(x, 8, rng),
}


def calibrate(media: pd.DataFrame) -> tuple[float, float]:
    """Platt scaling, with both classes and every generator weighted equally."""
    size = media.groupby(["label", "domain", "generator"])["logit"].transform("size")
    kinds = media.groupby("label")["generator"].transform(lambda g: media.loc[g.index].groupby(["domain", "generator"]).ngroups)
    weight = 1 / (size * kinds)
    fit = LogisticRegression(C=1e4).fit(media[["logit"]].to_numpy(), media["label"], sample_weight=weight * len(media) / 2)
    return float(fit.coef_[0, 0]), float(fit.intercept_[0])


def reals_for(media: pd.DataFrame, domain: str) -> pd.DataFrame:
    """Real media to pit a generator against: same origin if there is any, else all photos."""
    real = media[(media["label"] == 0) & (media["split"] == "test")]
    own = real[real["domain"] == domain]
    return own if len(own) else real[real["domain"] != "celebv"]


def table(media: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for (domain, gen), fake in media[(media["label"] == 1) & (media["split"] == split)].groupby(["domain", "generator"]):
        real = reals_for(media, domain)
        y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
        rows.append({"generator": gen, "domain": domain, **summary(y, np.r_[real["logit"], fake["logit"]])})
    return pd.DataFrame(rows)


def bootstrap_auc(media: pd.DataFrame, rounds: int = 500) -> list[float]:
    """95 % interval, resampling people so that repeated faces are not counted as new evidence."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    groups = [g[["label", "logit"]].to_numpy() for _, g in media.groupby("group")]
    out = []
    for _ in range(rounds):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < pick[:, 0].mean() < 1:
            out.append(roc_auc_score(pick[:, 0], pick[:, 1]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def overall(media: pd.DataFrame, split: str) -> dict:
    fakes = media[(media["label"] == 1) & (media["split"] == split)]
    real = media[(media["label"] == 0) & (media["split"] == "test")]
    both = pd.concat([real, fakes])
    per_gen = table(media, split)
    return {
        **summary(both["label"], both["logit"]),
        "auc_ci95": bootstrap_auc(both),
        "mean_generator_auc": float(per_gen["auc"].mean()),
        "worst_generator_auc": float(per_gen["auc"].min()),
        "ece": calibration_error(both["label"].to_numpy(), sigmoid(both["logit"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=REPORTS / "face")
    ap.add_argument("--quick", action="store_true", help="skip the degraded copies")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(str(args.checkpoint), device)

    def score(df, transform=None):
        return to_media(df.assign(logit=predict(net, EvalFaces(df, transform), device)))

    scale, offset = calibrate(score(load_manifest(["val"])))
    print(f"calibration: p = sigmoid({scale:.3f} * logit + {offset:.3f})")

    def calibrated(df, transform=None):
        media = score(df, transform)
        return media.assign(logit=media["logit"] * scale + offset)

    df = load_manifest(["test", "unseen"])
    media = calibrated(df)
    args.out.mkdir(parents=True, exist_ok=True)
    real = media[(media["label"] == 0)]
    result = {
        "checkpoint": str(args.checkpoint), "backbone": net.backbone_name,
        "calibration": {"scale": scale, "offset": offset},
        "test": overall(media, "test"), "unseen": overall(media, "unseen"),
        "real_recall_by_domain": {d: float((g["logit"] <= 0).mean()) for d, g in real.groupby("domain")},
        "per_generator": {s: table(media, s).to_dict("records") for s in ("test", "unseen")},
    }
    print(json.dumps({k: result[k] for k in ("test", "unseen", "real_recall_by_domain")}, indent=1))
    for s in ("test", "unseen"):
        print(f"\n{s}\n" + table(media, s).round(3).to_string(index=False))

    masked = calibrated(df, hide_face)
    result["face_hidden"] = {s: table(masked, s)[["generator", "domain", "auc"]].to_dict("records") for s in ("test", "unseen")}
    print("\nAUC with the face hidden (should be near 0.5)")
    print(pd.DataFrame(result["face_hidden"]["test"] + result["face_hidden"]["unseen"]).round(3).to_string(index=False))

    if not args.quick:
        result["corrupted"] = {}
        for name, fn in CORRUPTIONS.items():
            bad = calibrated(df, fn)
            result["corrupted"][name] = {s: {k: overall(bad, s)[k] for k in ("auc", "balanced_accuracy")} for s in ("test", "unseen")}
            print(f"{name:16s} test AUC {result['corrupted'][name]['test']['auc']:.4f}  "
                  f"unseen AUC {result['corrupted'][name]['unseen']['auc']:.4f}", flush=True)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    media.drop(columns=["source"]).to_parquet(args.out / "scores.parquet")


if __name__ == "__main__":
    main()
