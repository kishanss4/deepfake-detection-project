"""Measure the picture and motion experts once the choices have been made.

Calibration is fitted on validation data. The test split holds new content from
the generators seen in training, "unseen" holds generators that were not.

Usage:  python -m deepfake_detector.evaluate_synthetic pictures --run pic1
        python -m deepfake_detector.evaluate_synthetic motion --run motion1
Writes reports/synthetic/ or reports/motion/: metrics.json and scores.parquet
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from . import augment
from .evaluate import calibrate, overall, table
from .motion import MotionNet, load_embeddings
from .paths import REPORTS, RUNS
from .pictures import Collages, EvalPictures, breadth, repost, shrink, stills, video_frames
from .synthetic import SyntheticNet
from .tune_synthetic import map_auc, scores

DAMAGE = {
    "jpeg_q50": lambda x, rng: augment.jpeg(x, 50),
    "jpeg_q30": lambda x, rng: augment.jpeg(x, 30),
    "half_resolution": lambda x, rng: augment.jpeg(shrink(x, min(x.shape[:2]) / 2), 80),
    "blur": lambda x, rng: augment.cv2.GaussianBlur(x, (0, 0), 1.5),
    "noise": lambda x, rng: augment.noise(x, 8, rng),
}
KEYS = ["media", "label", "domain", "generator", "split", "group"]


def report(media: pd.DataFrame) -> dict:
    real = media[(media["label"] == 0) & (media["split"] == "test")]
    return {
        "test": overall(media, "test"), "unseen": overall(media, "unseen"),
        "real_recall_by_domain": {d: float((g["logit"] <= 0).mean()) for d, g in real.groupby("domain")},
        "per_generator": {s: table(media, s).to_dict("records") for s in ("test", "unseen")},
    }


def show(result: dict) -> None:
    for s in ("test", "unseen"):
        print(s, json.dumps({k: round(v, 4) for k, v in result[s].items() if isinstance(v, float)}))
        print(pd.DataFrame(result["per_generator"][s])[["generator", "domain", "n_real", "n_fake", "auc", "fake_recall", "real_recall"]].round(3).to_string(index=False))
    print("real passed:", {k: round(v, 3) for k, v in result["real_recall_by_domain"].items()})


def save(name: str, result: dict, media: pd.DataFrame) -> None:
    out = REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    media.to_parquet(out / "scores.parquet")
    show(result)


def pictures(run: str | None) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = SyntheticNet()
    if run:
        net.load_state_dict(torch.load(RUNS / run / "best.pt", map_location="cpu", weights_only=True)["model"])
    net.to(device)
    df = stills()

    def score(part: pd.DataFrame, change=repost) -> pd.DataFrame:
        return part.assign(logit=scores(net, EvalPictures(part, change), device)[0]).groupby(KEYS, as_index=False)["logit"].mean()

    scale, offset = calibrate(score(df[df["split"] == "val"]))
    print(f"calibration: p = sigmoid({scale:.3f} * logit + {offset:.3f})")

    def calibrated(part, change=repost):
        media = score(part, change)
        return media.assign(logit=media["logit"] * scale + offset)

    final = df[df["split"].isin(["test", "unseen"])]
    media = calibrated(final)
    result = {"run": run or "published weights", "calibration": {"scale": scale, "offset": offset}, **report(media)}
    result["corrupted"] = {}
    for name, change in DAMAGE.items():
        bad = calibrated(final, change)
        result["corrupted"][name] = {s: {k: overall(bad, s)[k] for k in ("auc", "balanced_accuracy")} for s in ("test", "unseen")}
        print(name, result["corrupted"][name], flush=True)
    old = calibrated(breadth())
    result["older_generators"] = {}
    for domain, g in old.groupby("domain"):
        real, fake = g[g["label"] == 0]["logit"], g[g["label"] == 1]["logit"]
        result["older_generators"][domain] = {"real_recall": float((real <= 0).mean()), "fake_recall": float((fake > 0).mean())}
    print("older generators", result["older_generators"])
    result["map_auc"] = {s: map_auc(net, Collages(pd.concat([final[(final["label"] == 0)], final[(final["label"] == 1) & (final["split"] == s)]])), device)
                         for s in ("test", "unseen")}
    print("map AUC", result["map_auc"])

    # Frames of a video are not photos: compression differs, so they get their own calibration.
    clips = video_frames()
    v_scale, v_offset = calibrate(score(clips[clips["split"] == "val"]))
    result["calibration"] = {"calibration": {"scale": scale, "offset": offset},
                             "videoCalibration": {"scale": v_scale, "offset": v_offset}}
    frames = score(clips[clips["split"].isin(["test", "unseen"])])
    frames["logit"] = frames["logit"] * v_scale + v_offset
    result["video_frames"] = report(frames)
    print("\nvideo, frames alone")
    show(result["video_frames"])
    print("\npictures")
    save("synthetic", result, media)


@torch.inference_mode()
def motion(run: str) -> None:
    net = MotionNet()
    net.load_state_dict(torch.load(RUNS / run / "best.pt", map_location="cpu", weights_only=True)["model"])
    net.eval()
    df, x = load_embeddings()
    df = df.assign(logit=net(torch.from_numpy(x)).numpy(), domain="video")
    df = df[df["copy"] == 0]
    equal, published = df[df["variant"] >= 0], df[df["variant"] < 0]
    scale, offset = calibrate(equal[equal["split"] == "val"])
    print(f"calibration: p = sigmoid({scale:.3f} * logit + {offset:.3f})")
    media = equal[equal["split"].isin(["test", "unseen"])].assign(logit=lambda d: d["logit"] * scale + offset)
    result = {"run": run, "calibration": {"scale": scale, "offset": offset}, **report(media)}
    as_is = published.assign(logit=published["logit"] * scale + offset)
    # No AUC here: in the published files size and frame rate differ between the classes.
    result["files_as_published"] = {
        "real_recall": float((as_is[as_is["label"] == 0]["logit"] <= 0).mean()),
        "fake_recall": {s: float((as_is[(as_is["label"] == 1) & (as_is["split"] == s)]["logit"] > 0).mean()) for s in ("test", "unseen")},
    }
    print("files as published", result["files_as_published"])
    save("motion", result, media.drop(columns=["frame_logit", "variant", "copy"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("expert", choices=["pictures", "motion"])
    ap.add_argument("--run")
    args = ap.parse_args()
    pictures(args.run) if args.expert == "pictures" else motion(args.run)


if __name__ == "__main__":
    main()
