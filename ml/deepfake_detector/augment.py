"""Image degradations and self-blended fakes, on aligned uint8 BGR face crops.

Two jobs:

1. `degrade` hides the nuisance differences between datasets (codec, sharpness,
   resolution, colour). It is applied to real and fake crops alike, so that the
   network cannot separate the classes by how a dataset was compressed.
2. `self_blend` turns a real face into a fake one by blending it with a slightly
   altered copy of itself (Shiohara & Yamasaki, CVPR 2022). The only evidence
   left is the blending itself, which nearly every face-swap pipeline shares, so
   it teaches cues that carry over to generators absent from the training set.
"""
from __future__ import annotations

import cv2
import numpy as np

from .faces import CROP_SIZE

Rng = np.random.Generator

# --------------------------------------------------------------------------
# Degradations


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def webp(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def rescale(img: np.ndarray, factor: float, rng: Rng) -> np.ndarray:
    """Lose resolution: shrink, then return to the original size."""
    h, w = img.shape[:2]
    down = int(rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    up = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    small = cv2.resize(img, (max(8, int(w * factor)), max(8, int(h * factor))), interpolation=down)
    return cv2.resize(small, (w, h), interpolation=up)


def noise(img: np.ndarray, sigma: float, rng: Rng) -> np.ndarray:
    n = rng.normal(0, sigma, img.shape[:2] + ((3,) if rng.random() < 0.5 else (1,)))
    return (img + n).clip(0, 255).astype(np.uint8)


def sharpen(img: np.ndarray, amount: float) -> np.ndarray:
    soft = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + amount, soft, -amount, 0)


def colour(img: np.ndarray, rng: Rng, strength: float = 1.0) -> np.ndarray:
    """Brightness, contrast, gamma, saturation, hue and white-balance jitter."""
    x = img.astype(np.float32)
    x *= 1 + rng.uniform(-0.12, 0.12, 3).astype(np.float32) * strength
    mean = x.mean()
    x = (x - mean) * (1 + rng.uniform(-0.25, 0.25) * strength) + mean
    x += rng.uniform(-22, 22) * strength
    x = 255 * (x.clip(0, 255) / 255) ** np.float32(np.exp(rng.uniform(-0.25, 0.25) * strength))
    hsv = cv2.cvtColor(x.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + round(rng.uniform(-6, 6) * strength)) % 180
    hsv[..., 1] = (hsv[..., 1] * (1 + rng.uniform(-0.3, 0.3) * strength)).clip(0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def jitter_geometry(img: np.ndarray, rng: Rng) -> np.ndarray:
    """Small pose noise, as face detectors are never pixel-perfect."""
    s = img.shape[0]
    m = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-8, 8), rng.uniform(0.92, 1.1))
    m[:, 2] += rng.uniform(-0.03, 0.03, 2) * s
    return cv2.warpAffine(img, m, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def degrade(img: np.ndarray, rng: Rng) -> np.ndarray:
    if rng.random() < 0.5:
        img = jitter_geometry(img, rng)
    if rng.random() < 0.7:
        img = colour(img, rng)
    if rng.random() < 0.04:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    ops = []
    if rng.random() < 0.5:
        ops.append(lambda x: rescale(x, rng.uniform(0.3, 0.95), rng))
    r = rng.random()
    if r < 0.2:
        ops.append(lambda x: cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.8)))
    elif r < 0.35:
        ops.append(lambda x: sharpen(x, rng.uniform(0.2, 1.0)))
    if rng.random() < 0.25:
        ops.append(lambda x: noise(x, rng.uniform(1, 9), rng))
    if rng.random() < 0.6:
        ops.append(lambda x: jpeg(x, rng.integers(35, 98)))
    for i in rng.permutation(len(ops)):
        img = ops[i](img)
    # Whatever happened upstream, the last encoder is the same for both classes.
    if rng.random() < 0.8:
        img = jpeg(img, rng.integers(45, 100)) if rng.random() < 0.8 else webp(img, rng.integers(45, 100))
    return img


def cutout(img: np.ndarray, rng: Rng) -> np.ndarray:
    """Hide a patch, so the verdict cannot hang on a single region."""
    s = img.shape[0]
    h, w = (rng.uniform(0.12, 0.35, 2) * s).astype(int)
    y, x = rng.integers(0, s - h), rng.integers(0, s - w)
    img = img.copy()
    img[y : y + h, x : x + w] = rng.integers(0, 256, 3) if rng.random() < 0.5 else img.mean((0, 1))
    return img


# --------------------------------------------------------------------------
# Self-blended fakes

# Face outline in the aligned crop. Alignment puts the eyes at y=101, the nose
# tip at y=138 and the mouth corners at y=175 in every crop, so one outline fits
# frontal faces and random deformation covers the rest.
_JAW = np.array([[50, 96], [52, 122], [58, 150], [69, 178], [86, 203], [107, 219], [128, 225],
                 [149, 219], [170, 203], [187, 178], [198, 150], [204, 122], [206, 96]], np.float32)
_BROWS = np.array([[192, 80], [165, 72], [128, 78], [91, 72], [64, 80]], np.float32)
_FOREHEAD = np.array([[196, 66], [172, 42], [128, 32], [84, 42], [60, 66]], np.float32)
_MOUTH = np.array([[80, 160], [104, 148], [128, 144], [152, 148], [176, 160], [172, 186], [150, 206],
                   [128, 211], [106, 206], [84, 186]], np.float32)
_INNER = np.array([[72, 82], [98, 74], [128, 78], [158, 74], [184, 82], [182, 120], [168, 168],
                   [150, 192], [128, 198], [106, 192], [88, 168], [74, 120]], np.float32)


def _smooth_field(rng: Rng, size: int, cells: int, amplitude: float) -> np.ndarray:
    coarse = rng.uniform(-amplitude, amplitude, (cells, cells, 2)).astype(np.float32)
    return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)


def blend_mask(rng: Rng, size: int = CROP_SIZE) -> np.ndarray:
    """Random soft mask, 0..1 float32, over all or part of the face."""
    kind = rng.choice(5, p=[0.35, 0.2, 0.25, 0.12, 0.08])
    if kind == 0:
        pts = np.vstack([_JAW, _BROWS])
    elif kind == 1:
        pts = np.vstack([_JAW, _FOREHEAD])
    elif kind == 2:
        pts = _INNER
    elif kind == 3:
        pts = _MOUTH
    else:  # an eye band or half a face
        pts = np.vstack([_JAW, _BROWS])
    pts = pts * (size / CROP_SIZE) + rng.normal(0, 0.012 * size, pts.shape).astype(np.float32)
    centre = pts.mean(0)
    pts = ((pts - centre) * rng.uniform(0.88, 1.08, 2) + centre + rng.uniform(-0.03, 0.03, 2) * size).astype(np.float32)
    mask = np.zeros((size, size), np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts).astype(np.int32), 1.0)
    if kind == 4:
        if rng.random() < 0.5:
            mask[int(size * rng.uniform(0.45, 0.55)) :] = 0
        else:
            mask[:, : int(size * rng.uniform(0.4, 0.6))] = 0

    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    f = _smooth_field(rng, size, int(rng.integers(4, 8)), 0.05 * size)
    mask = cv2.remap(mask, xs + f[..., 0], ys + f[..., 1], cv2.INTER_LINEAR)

    sigma = rng.uniform(0.004, 0.045) * size
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    if rng.random() < 0.5:  # pull the soft edge inwards
        mask = cv2.GaussianBlur((mask > 0.95).astype(np.float32), (0, 0), sigma)
    peak = float(mask.max())
    if peak < 1e-3:
        return np.zeros_like(mask)
    return mask / peak * rng.choice([0.35, 0.5, 0.75, 1.0, 1.0, 1.0])


def _alter(img: np.ndarray, rng: Rng) -> np.ndarray:
    """Make one copy differ subtly in colour and frequency content."""
    img = colour(img, rng, 0.8)
    r = rng.random()
    if r < 0.45:
        img = rescale(img, rng.uniform(0.25, 0.8), rng)
    elif r < 0.7:
        img = sharpen(img, rng.uniform(0.3, 1.2))
    elif r < 0.85:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    return img


def self_blend(img: np.ndarray, rng: Rng) -> np.ndarray:
    size = img.shape[0]
    inner, outer = img, img
    if rng.random() < 0.5:
        inner = _alter(inner, rng)
    else:
        outer = _alter(outer, rng)
    # Misplace the inner face by a few pixels, like an imperfect swap.
    m = cv2.getRotationMatrix2D((size / 2, size * 0.54), rng.uniform(-2, 2), rng.uniform(0.96, 1.05))
    m[:, 2] += rng.uniform(-0.025, 0.025, 2) * size
    inner = cv2.warpAffine(inner, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.4:
        f = _smooth_field(rng, size, 5, 0.012 * size)
        ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
        inner = cv2.remap(inner, xs + f[..., 0], ys + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = blend_mask(rng, size)[..., None]
    return (inner * mask + outer * (1 - mask)).round().clip(0, 255).astype(np.uint8)
