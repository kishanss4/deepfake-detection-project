import assert from 'node:assert/strict';
import test from 'node:test';
import { cut, fill, pickWindows, roundHalfEven, spectrogram, speechFrames, WINDOW, windowStarts } from '../src/lib/voice.js';

// [length, most, starts], computed with ml/deepfake_detector/voice.py (windows) on 17 December 2026.
const PYTHON = [
  [16000, 6, [0]], [63999, 24, [0]], [64000, 24, [0]], [64001, 1, [0]], [64001, 3, [0, 1]], [96000, 3, [0, 32000]],
  [96001, 1, [0]], [96001, 6, [0, 16000, 32001]], [200000, 3, [0, 68000, 136000]],
  [200000, 24, [0, 27200, 54400, 81600, 108800, 136000]], [1000000, 3, [0, 468000, 936000]],
  [1000000, 6, [0, 187200, 374400, 561600, 748800, 936000]],
  [1000000, 24, [0, 40696, 81391, 122087, 162783, 203478, 244174, 284870, 325565, 366261, 406957, 447652, 488348, 529043,
    569739, 610435, 651130, 691826, 732522, 773217, 813913, 854609, 895304, 936000]],
];

test('windows start where the Python code puts them', () => {
  for (const [length, most, starts] of PYTHON) assert.deepEqual(windowStarts(length, most), starts, `${length} samples, ${most} windows`);
});

test('halves round to the even neighbour, like numpy', () => {
  assert.deepEqual([0.5, 1.5, 2.5, 16000.5, 2.4, 2.6].map(roundHalfEven), [0, 2, 2, 16000, 2, 3]);
});

test('a short recording is repeated to fill a window', () => {
  const wave = fill(Float32Array.from([1, 2, 3]));
  assert.equal(wave.length, WINDOW);
  assert.deepEqual([...wave.subarray(0, 7)], [1, 2, 3, 1, 2, 3, 1]);
});

/** Ten seconds: speech-loud noise, then silence with faint hiss, then speech again. */
function talkPauseTalk() {
  const wave = new Float32Array(10 * 16000);
  let seed = 1;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let i = 0; i < wave.length; i++) {
    const t = i / 16000;
    wave[i] = random() * (t < 3 || t >= 7 ? 0.3 : 0.0005);
  }
  return wave;
}

test('speech is told from pauses by loudness', () => {
  const { voiced, share } = speechFrames(talkPauseTalk());
  assert.ok(Math.abs(share - 0.6) < 0.02, `share ${share}`);
  assert.equal(voiced[50], 1); // 1 s
  assert.equal(voiced[250], 0); // 5 s
});

test('windows that are mostly pause are not judged', () => {
  const { starts } = pickWindows(talkPauseTalk(), 24);
  // Candidates at 0, 2, 4 and 6 s; the one at 4 s holds no speech and the one at 2 s only a quarter.
  assert.deepEqual(starts.map((s) => s / 16000), [0, 6]);
  const silent = pickWindows(new Float32Array(8 * 16000), 24);
  assert.deepEqual(silent.starts, []);
  assert.equal(silent.speech, 0);
});

test('a recording that is all speech gets exactly the windows of the Python code', () => {
  const wave = new Float32Array(1000000).map((_, i) => Math.sin(i / 7) * 0.3);
  assert.deepEqual(pickWindows(wave, 6).starts, windowStarts(1000000, 6));
});

test('windows are cut out in order', () => {
  const wave = Float32Array.from({ length: 96000 }, (_, i) => i);
  const out = cut(wave, [0, 32000]);
  assert.equal(out.length, 2 * WINDOW);
  assert.equal(out[WINDOW], 32000);
});

test('a pure tone shows up in its own frequency band', () => {
  const wave = Float32Array.from({ length: 32000 }, (_, i) => Math.sin((2 * Math.PI * 1000 * i) / 16000));
  const { columns, bins, data } = spectrogram(wave, 50);
  assert.equal(columns, 50);
  const column = data.subarray(25 * bins, 26 * bins);
  assert.equal(column.indexOf(Math.max(...column)), 32); // 1000 Hz of 8000 Hz over 256 bands
  assert.ok(column[200] < 100);
});
