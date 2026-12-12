"""Face detection (YuNet) and alignment.

This file has a line-for-line twin in web/src/lib/faces.js. The detector decode,
the similarity fit and the resampling are written out by hand, not left to
library defaults, so that the crop the browser feeds the model is the same crop
the model was trained and evaluated on. web/test/parity.test.mjs checks it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import onnxruntime as ort

from .paths import ASSETS

DET_SIZE = 640          # YuNet input side; frames are letterboxed into it
STRIDES = (8, 16, 32)
SCORE_THRESHOLD = 0.7
NMS_IOU = 0.3
MIN_EYE_DISTANCE = 14.0 # px in the source frame; smaller faces hold no evidence

CROP_SIZE = 256
# Where the eyes, nose and mouth corners land in a CROP_SIZE crop. These are the
# ArcFace landmarks, scaled down so the crop also has forehead, chin and some
# background: blending seams sit on the face outline, which a tight crop cuts off.
_ARCFACE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float64,
)
TEMPLATE = (_ARCFACE - [56.0, 72.0]) * 1.8 + [128.0, 138.0]


@dataclass
class Face:
    box: np.ndarray        # x, y, w, h in image pixels
    landmarks: np.ndarray  # 5x2: eye, eye, nose, mouth corner, mouth corner
    score: float


@lru_cache(maxsize=1)
def _session() -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # parallelism comes from worker processes
    opts.log_severity_level = 3
    return ort.InferenceSession(
        str(ASSETS / "face_detection_yunet_2023mar.onnx"), opts, providers=["CPUExecutionProvider"]
    )


def resample(image: np.ndarray, inv: np.ndarray, width: int, height: int, border: int) -> np.ndarray:
    """Affine warp; `inv` maps output pixels to source pixels (0 = first pixel's centre).

    When shrinking, each output pixel averages k x k bilinear samples. That
    avoids aliasing and, unlike library "area" modes, is trivial to reproduce.
    """
    step = math.sqrt(abs(inv[0, 0] * inv[1, 1] - inv[0, 1] * inv[1, 0]))  # source pixels per output pixel
    k = min(8, max(1, math.ceil(step - 0.25)))
    m = inv.copy()
    m[:, :2] /= k
    m[:, 2] = inv[:, 2] + inv[:, :2] @ [0.5 / k - 0.5, 0.5 / k - 0.5]
    big = cv2.warpAffine(image, m, (width * k, height * k),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=border)
    return big if k == 1 else cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)


def detect(image_bgr: np.ndarray) -> list[Face]:
    """Return the faces in an image, largest first."""
    h, w = image_bgr.shape[:2]
    scale = DET_SIZE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    inv = np.array([[1 / scale, 0, 0.5 / scale - 0.5], [0, 1 / scale, 0.5 / scale - 0.5]])
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), np.float32)
    canvas[:nh, :nw] = resample(image_bgr, inv, nw, nh, cv2.BORDER_REPLICATE)
    sess = _session()
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, {sess.get_inputs()[0].name: canvas.transpose(2, 0, 1)[None]})))
    return _nms(_decode(out, scale))


def _decode(out: dict[str, np.ndarray], scale: float) -> list[Face]:
    faces = []
    for stride in STRIDES:
        cols = DET_SIZE // stride
        cls = out[f"cls_{stride}"].reshape(-1).clip(0, 1)
        obj = out[f"obj_{stride}"].reshape(-1).clip(0, 1)
        bbox = out[f"bbox_{stride}"].reshape(-1, 4)
        kps = out[f"kps_{stride}"].reshape(-1, 10)
        score = np.sqrt(cls * obj)
        for i in np.flatnonzero(score >= SCORE_THRESHOLD):
            r, c = divmod(int(i), cols)
            cx, cy = (c + bbox[i, 0]) * stride, (r + bbox[i, 1]) * stride
            bw, bh = math.exp(bbox[i, 2]) * stride, math.exp(bbox[i, 3]) * stride
            pts = (kps[i].reshape(5, 2) + [c, r]) * stride
            faces.append(
                Face(np.array([cx - bw / 2, cy - bh / 2, bw, bh]) / scale, pts / scale, float(score[i]))
            )
    return faces


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _nms(faces: list[Face]) -> list[Face]:
    keep: list[Face] = []
    for f in sorted(faces, key=lambda f: -f.score):
        if all(_iou(f.box, k.box) <= NMS_IOU for k in keep):
            keep.append(f)
    return sorted(keep, key=lambda f: -f.box[2] * f.box[3])


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares (a, b, tx, ty) with dst = [[a, -b], [b, a]] @ src + t."""
    sc, dc = src.mean(0), dst.mean(0)
    s, d = src - sc, dst - dc
    norm = (s**2).sum()
    a = (s * d).sum() / norm
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum() / norm
    return a, b, dc[0] - a * sc[0] + b * sc[1], dc[1] - b * sc[0] - a * sc[1]


def eye_distance(face: Face) -> float:
    return float(np.hypot(*(face.landmarks[1] - face.landmarks[0])))


def align(image_bgr: np.ndarray, landmarks: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Warp a face to the template."""
    a, b, tx, ty = similarity(landmarks, TEMPLATE * (size / CROP_SIZE))
    inv = np.array([[a, b, -(a * tx + b * ty)], [-b, a, b * tx - a * ty]]) / (a * a + b * b)
    return resample(image_bgr, inv, size, size, cv2.BORDER_REPLICATE)


def largest_face_crop(image_bgr: np.ndarray) -> tuple[np.ndarray, Face] | None:
    """Aligned crop of the biggest usable face, or None."""
    for face in detect(image_bgr):
        if eye_distance(face) >= MIN_EYE_DISTANCE:
            return align(image_bgr, face.landmarks), face
    return None
