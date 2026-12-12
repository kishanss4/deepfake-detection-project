"""Metrics, at face level and at media (video / photo) level."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def pool(logits: np.ndarray) -> float:
    """One logit for a video from its per-frame logits (web/src/lib/verdict.js mirrors this)."""
    return float(np.mean(logits))


def to_media(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-crop rows (column "logit") to one row per image or video."""
    keys = ["source", "media", "label", "domain", "generator", "split", "group"]
    return df.groupby(keys, as_index=False).agg(logit=("logit", pool), crops=("logit", "size"))


def eer(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the score threshold where it occurs."""
    fpr, tpr, thr = roc_curve(y, s)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(thr[i])


def summary(y: np.ndarray, s: np.ndarray, threshold: float = 0.0) -> dict[str, float]:
    y, s = np.asarray(y), np.asarray(s, np.float64)
    pred = s > threshold
    tpr, tnr = float(pred[y == 1].mean()), float((~pred[y == 0]).mean())
    fpr, tp, _ = roc_curve(y, s)
    return {
        "n_real": int((y == 0).sum()),
        "n_fake": int((y == 1).sum()),
        "auc": float(roc_auc_score(y, s)),
        "ap": float(average_precision_score(y, s)),
        "eer": eer(y, s)[0],
        "balanced_accuracy": (tpr + tnr) / 2,
        "fake_recall": tpr,
        "real_recall": tnr,
        "fake_recall_at_1pct_fpr": float(tp[np.searchsorted(fpr, 0.01, side="right") - 1]),
    }


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the fake probability."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()))
