// Input for the whole-picture expert. Twin of `view` in
// ml/deepfake_detector/synthetic.py; test/parity.test.mjs compares them.

import { resample } from './faces.js';

export const SHORT_EDGE = 440;
export const VIEW_SIZE = 384;

function toPlanes(rgb, size) {
  const plane = size * size;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    input[i] = Math.round(rgb[i * 3]);
    input[plane + i] = Math.round(rgb[i * 3 + 1]);
    input[2 * plane + i] = Math.round(rgb[i * 3 + 2]);
  }
  return input;
}

/** A VIEW_SIZE square whose top-left is (ox, oy) after scaling the short edge to SHORT_EDGE. */
function viewAt(image, ox, oy) {
  const s = Math.min(image.width, image.height) / SHORT_EDGE;
  const inv = [s, 0, (ox + 0.5) * s - 0.5, 0, s, (oy + 0.5) * s - 0.5];
  return toPlanes(resample(image, inv, VIEW_SIZE, VIEW_SIZE), VIEW_SIZE);
}

/** The view the model was trained on. */
export function centreView(image) {
  const s = Math.min(image.width, image.height) / SHORT_EDGE;
  return viewAt(image, (image.width / s - VIEW_SIZE) / 2, (image.height / s - VIEW_SIZE) / 2);
}

/**
 * Views along the long side, so that content outside the centre square is not
 * ignored in wide and tall pictures. The centre view comes first.
 */
export function coveringViews(image, max = 5) {
  const s = Math.min(image.width, image.height) / SHORT_EDGE;
  const [w, h] = [image.width / s, image.height / s];
  const span = Math.max(w, h) - VIEW_SIZE;
  const count = Math.min(max, Math.ceil(span / VIEW_SIZE) + 1);
  const offsets = count < 3 ? [span / 2] : Array.from({ length: count }, (_, i) => (span * i) / (count - 1));
  offsets.sort((a, b) => Math.abs(a - span / 2) - Math.abs(b - span / 2));
  return offsets.map((o) => {
    const [ox, oy] = w >= h ? [o, (h - VIEW_SIZE) / 2] : [(w - VIEW_SIZE) / 2, o];
    return {
      input: viewAt(image, ox, oy),
      box: [ox * s, oy * s, VIEW_SIZE * s, VIEW_SIZE * s],
    };
  });
}
