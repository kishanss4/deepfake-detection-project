// The browser must feed the models the same pixels as the Python code that
// trained them. Fixtures: ml/tests/make_parity_fixtures.py.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as ort from 'onnxruntime-node';
import { align, classifierInput, CROP_SIZE, decodeFaces, detectorInput, DET_SIZE, INPUT_SIZE } from '../src/lib/faces.js';
import { centreView, coveringViews, VIEW_SIZE } from '../src/lib/synthetic.js';
import { decodePng } from './png.mjs';

const at = (name) => new URL(`./fixtures/parity/${name}`, import.meta.url);
const png = (name) => decodePng(readFileSync(at(name)));
const expected = JSON.parse(readFileSync(at('expected.json')));
const detector = ort.InferenceSession.create(readFileSync(new URL('../../ml/assets/face_detection_yunet_2023mar.onnx', import.meta.url)));

/** Mean and largest difference between an RGBA picture and `value(x, y, channel)`. */
function difference(picture, size, value) {
  let [sum, worst] = [0, 0];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) for (let c = 0; c < 3; c++) {
    const d = Math.abs(picture.data[(y * size + x) * 4 + c] - value(x, y, c));
    sum += d;
    worst = Math.max(worst, d);
  }
  return { mean: sum / (size * size * 3), worst };
}

for (const name of Object.keys(expected)) {
  test(`${name}: face position`, async () => {
    const image = png(`${name}.png`);
    const { input, scale } = detectorInput(image);
    const session = await detector;
    const raw = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, DET_SIZE, DET_SIZE]) });
    const [face] = decodeFaces(Object.fromEntries(Object.entries(raw).map(([k, t]) => [k, t.data])), scale);
    const eyes = Math.hypot(...[0, 1].map((i) => expected[name].landmarks[0][i] - expected[name].landmarks[1][i]));
    face.landmarks.flat().forEach((v, i) => {
      const off = Math.abs(v - expected[name].landmarks.flat()[i]) / eyes;
      assert.ok(off < 0.01, `landmark ${i} is off by ${(off * 100).toFixed(2)}% of the eye distance`);
    });
    face.box.forEach((v, i) => assert.ok(Math.abs(v - expected[name].box[i]) / eyes < 0.02));
  });

  test(`${name}: aligned face`, () => {
    const crop = align(png(`${name}.png`), expected[name].landmarks);
    const { mean, worst } = difference(png(`${name}-face.png`), CROP_SIZE, (x, y, c) => Math.round(crop[(y * CROP_SIZE + x) * 3 + c]));
    assert.ok(mean < 0.5 && worst <= 8, `mean ${mean.toFixed(3)}, worst ${worst}`);
  });

  test(`${name}: view for the picture model`, () => {
    const view = centreView(png(`${name}.png`));
    const plane = VIEW_SIZE * VIEW_SIZE;
    const { mean, worst } = difference(png(`${name}-view.png`), VIEW_SIZE, (x, y, c) => view[c * plane + y * VIEW_SIZE + x]);
    assert.ok(mean < 0.5 && worst <= 8, `mean ${mean.toFixed(3)}, worst ${worst}`);
  });
}

test('the classifier sees the centre of the crop', () => {
  const crop = Float32Array.from({ length: CROP_SIZE * CROP_SIZE * 3 }, (_, i) => i % 251);
  const input = classifierInput(crop);
  assert.equal(input.length, 3 * INPUT_SIZE * INPUT_SIZE);
  const margin = (CROP_SIZE - INPUT_SIZE) / 2;
  assert.equal(input[0], crop[(margin * CROP_SIZE + margin) * 3]);
});

test('wide pictures are covered from edge to edge, centre first', () => {
  const image = { width: 1200, height: 300, data: new Uint8ClampedArray(1200 * 300 * 4) };
  const boxes = coveringViews(image).map((v) => v.box);
  assert.ok(Math.abs(boxes[0][0] + boxes[0][2] / 2 - 600) < 1);
  assert.ok(Math.min(...boxes.map((b) => b[0])) < 1);
  assert.ok(Math.max(...boxes.map((b) => b[0] + b[2])) > 1199);
});
