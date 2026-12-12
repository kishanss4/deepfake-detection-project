// Face detection (YuNet) and alignment.
//
// Line-for-line twin of ml/deepfake_detector/faces.py. The model only deserves
// its test scores if the browser feeds it the same crop Python did, so change
// both files together; test/parity.test.mjs compares them.
//
// Images are { data: RGBA bytes, width, height }, i.e. what getImageData returns.

export const DET_SIZE = 640;
const STRIDES = [8, 16, 32];
const SCORE_THRESHOLD = 0.7;
const NMS_IOU = 0.3;
export const MIN_EYE_DISTANCE = 14;

export const CROP_SIZE = 256;
export const INPUT_SIZE = 224;
const ARCFACE = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];
export const TEMPLATE = ARCFACE.map(([x, y]) => [(x - 56) * 1.8 + 128, (y - 72) * 1.8 + 138]);

/**
 * Affine warp into an RGB float array. `inv` = [a, b, c, d, e, f] maps an output
 * pixel (x, y) to the source position (ax + by + c, dx + ey + f), where 0 is the
 * centre of the first pixel. Shrinking averages k x k bilinear samples.
 */
export function resample(image, inv, width, height) {
  const { data, width: sw, height: sh } = image;
  const [a, b, c, d, e, f] = inv;
  const step = Math.sqrt(Math.abs(a * e - b * d));
  const k = Math.min(8, Math.max(1, Math.ceil(step - 0.25)));
  const weight = 1 / (k * k);
  const out = new Float32Array(width * height * 3);
  const maxX = sw - 1;
  const maxY = sh - 1;
  let o = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++, o += 3) {
      let r = 0;
      let g = 0;
      let bl = 0;
      for (let j = 0; j < k; j++) {
        const v = y + (j + 0.5) / k - 0.5;
        for (let i = 0; i < k; i++) {
          const u = x + (i + 0.5) / k - 0.5;
          const px = a * u + b * v + c;
          const py = d * u + e * v + f;
          const fx = Math.floor(px);
          const fy = Math.floor(py);
          const wx = px - fx;
          const wy = py - fy;
          // Clamping repeats the border pixels outside the image.
          const x0 = fx < 0 ? 0 : fx > maxX ? maxX : fx;
          const x1 = fx + 1 < 0 ? 0 : fx + 1 > maxX ? maxX : fx + 1;
          const y0 = (fy < 0 ? 0 : fy > maxY ? maxY : fy) * sw;
          const y1 = (fy + 1 < 0 ? 0 : fy + 1 > maxY ? maxY : fy + 1) * sw;
          const p00 = (y0 + x0) * 4;
          const p10 = (y0 + x1) * 4;
          const p01 = (y1 + x0) * 4;
          const p11 = (y1 + x1) * 4;
          const w00 = (1 - wx) * (1 - wy);
          const w10 = wx * (1 - wy);
          const w01 = (1 - wx) * wy;
          const w11 = wx * wy;
          r += data[p00] * w00 + data[p10] * w10 + data[p01] * w01 + data[p11] * w11;
          g += data[p00 + 1] * w00 + data[p10 + 1] * w10 + data[p01 + 1] * w01 + data[p11 + 1] * w11;
          bl += data[p00 + 2] * w00 + data[p10 + 2] * w10 + data[p01 + 2] * w01 + data[p11 + 2] * w11;
        }
      }
      out[o] = r * weight;
      out[o + 1] = g * weight;
      out[o + 2] = bl * weight;
    }
  }
  return out;
}

/** Detector input: the image letterboxed into the top-left corner, BGR, 0..255. */
export function detectorInput(image) {
  const scale = DET_SIZE / Math.max(image.width, image.height);
  const w = Math.max(1, Math.round(image.width * scale));
  const h = Math.max(1, Math.round(image.height * scale));
  const s = 1 / scale;
  const rgb = resample(image, [s, 0, 0.5 * s - 0.5, 0, s, 0.5 * s - 0.5], w, h);
  const plane = DET_SIZE * DET_SIZE;
  const input = new Float32Array(3 * plane);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const from = (y * w + x) * 3;
      const to = y * DET_SIZE + x;
      input[to] = rgb[from + 2];
      input[plane + to] = rgb[from + 1];
      input[2 * plane + to] = rgb[from];
    }
  }
  return { input, scale };
}

const clamp01 = (v) => Math.min(1, Math.max(0, v));

/** Decode YuNet outputs (name -> flat array) into faces, largest first. */
export function decodeFaces(out, scale) {
  const faces = [];
  for (const stride of STRIDES) {
    const cols = DET_SIZE / stride;
    const cls = out[`cls_${stride}`];
    const obj = out[`obj_${stride}`];
    const bbox = out[`bbox_${stride}`];
    const kps = out[`kps_${stride}`];
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(clamp01(cls[i]) * clamp01(obj[i]));
      if (score < SCORE_THRESHOLD) continue;
      const r = Math.floor(i / cols);
      const c = i % cols;
      const cx = (c + bbox[i * 4]) * stride;
      const cy = (r + bbox[i * 4 + 1]) * stride;
      const w = Math.exp(bbox[i * 4 + 2]) * stride;
      const h = Math.exp(bbox[i * 4 + 3]) * stride;
      const landmarks = [];
      for (let n = 0; n < 5; n++) {
        landmarks.push([
          ((kps[i * 10 + 2 * n] + c) * stride) / scale,
          ((kps[i * 10 + 2 * n + 1] + r) * stride) / scale,
        ]);
      }
      faces.push({
        box: [(cx - w / 2) / scale, (cy - h / 2) / scale, w / scale, h / scale],
        landmarks,
        score,
      });
    }
  }
  return nonMaxSuppression(faces);
}

function iou(a, b) {
  const w = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a[2] * a[3] + b[2] * b[3] - w * h);
}

function nonMaxSuppression(faces) {
  const keep = [];
  for (const face of faces.sort((p, q) => q.score - p.score)) {
    if (keep.every((k) => iou(face.box, k.box) <= NMS_IOU)) keep.push(face);
  }
  return keep.sort((p, q) => q.box[2] * q.box[3] - p.box[2] * p.box[3]);
}

/** Least-squares [a, b, tx, ty] with dst = [[a, -b], [b, a]] * src + t. */
export function similarity(src, dst) {
  const n = src.length;
  const mean = (pts, i) => pts.reduce((sum, p) => sum + p[i], 0) / n;
  const [sx, sy, dx, dy] = [mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1)];
  let norm = 0;
  let a = 0;
  let b = 0;
  for (let i = 0; i < n; i++) {
    const [x, y] = [src[i][0] - sx, src[i][1] - sy];
    const [u, v] = [dst[i][0] - dx, dst[i][1] - dy];
    norm += x * x + y * y;
    a += x * u + y * v;
    b += x * v - y * u;
  }
  a /= norm;
  b /= norm;
  return [a, b, dx - a * sx + b * sy, dy - b * sx - a * sy];
}

export const eyeDistance = (face) =>
  Math.hypot(face.landmarks[1][0] - face.landmarks[0][0], face.landmarks[1][1] - face.landmarks[0][1]);

/** Aligned face crop as RGB floats, CROP_SIZE x CROP_SIZE. */
export function align(image, landmarks) {
  const [a, b, tx, ty] = similarity(landmarks, TEMPLATE);
  const det = a * a + b * b;
  const inv = [a / det, b / det, -(a * tx + b * ty) / det, -b / det, a / det, (b * tx - a * ty) / det];
  return resample(image, inv, CROP_SIZE, CROP_SIZE);
}

/** Model input (RGB planes, 0..255) from an aligned crop: its centre INPUT_SIZE square. */
export function classifierInput(crop) {
  const margin = (CROP_SIZE - INPUT_SIZE) / 2;
  const plane = INPUT_SIZE * INPUT_SIZE;
  const input = new Float32Array(3 * plane);
  for (let y = 0; y < INPUT_SIZE; y++) {
    for (let x = 0; x < INPUT_SIZE; x++) {
      const from = ((y + margin) * CROP_SIZE + x + margin) * 3;
      const to = y * INPUT_SIZE + x;
      // Python warps into 8-bit images, so round here as well.
      input[to] = Math.round(crop[from]);
      input[plane + to] = Math.round(crop[from + 1]);
      input[2 * plane + to] = Math.round(crop[from + 2]);
    }
  }
  return input;
}
