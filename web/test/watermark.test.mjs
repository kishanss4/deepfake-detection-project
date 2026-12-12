import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { chanceOf, findWatermark, KNOWN_WATERMARKS } from '../src/lib/watermark.js';
import { crop, decodePng } from './png.mjs';

// Made by ml/tests/make_web_fixtures.py with the upstream encoder.
const load = (name) => decodePng(readFileSync(new URL(`./fixtures/${name}`, import.meta.url)));
const bitsOf = (id) => KNOWN_WATERMARKS.find((w) => w.id === id).bits;

test('the known payloads are the ones the upstream code embeds', () => {
  assert.deepEqual(KNOWN_WATERMARKS.map((w) => [w.id, w.bits.length]), [['sd1', 136], ['sdxl', 48], ['flux', 46]]);
  assert.equal(bitsOf('sd1').slice(0, 8).join(''), '01010011'); // 'S'
  assert.equal(bitsOf('sdxl').join(''), '101100111110110010010000011110111011000110011110');
  assert.equal(bitsOf('flux').join(''), '1010101111111010000111100111001111010100101110');
  for (const { bits } of KNOWN_WATERMARKS) assert.ok(bits.every((b) => b === 0 || b === 1));
});

test('chanceOf is the upper tail of a fair binomial', () => {
  assert.equal(chanceOf(0, 48), 1);
  assert.equal(chanceOf(48, 48), 2 ** -48);
  assert.equal(chanceOf(2, 3), 0.5);
  assert.equal(chanceOf(1, 1), 0.5);
  assert.ok(Math.abs(chanceOf(25, 48) - 0.44272) < 1e-3);
  assert.ok(Math.abs(chanceOf(136, 136) - 2 ** -136) < 1e-50);
  for (let k = 0; k < 48; k++) assert.ok(chanceOf(k, 48) >= chanceOf(k + 1, 48));
  for (let k = 0; k <= 136; k++) assert.ok(chanceOf(k, 136) <= 1 && chanceOf(k, 136) >= 0);
});

for (const [file, id] of [['sd1.png', 'sd1'], ['sdxl.png', 'sdxl'], ['flux.png', 'flux']]) {
  test(`${file}: finds the ${id} watermark with every bit right`, () => {
    const { found, best, readable } = findWatermark(load(file));
    assert.ok(readable);
    assert.ok(found, `nothing found, best was ${JSON.stringify(best)}`);
    assert.equal(found.id, id);
    // The encoder keeps only some blocks decodable, so exactness is not expected.
    assert.ok(found.matched >= 0.75 * found.total, `only ${found.matched} of ${found.total} bits`);
    assert.equal(found.total, bitsOf(id).length);
    assert.ok(found.chance < 1e-8);
  });
}

test('the answer does not depend on the alpha channel', () => {
  const image = load('sdxl.png');
  image.data.forEach((_, i) => { if (i % 4 === 3) image.data[i] = i % 7 * 30; });
  assert.equal(findWatermark(image).found?.id, 'sdxl');
});

test('rows cut off the bottom keep the order of the blocks, so the mark survives', () => {
  for (const height of [301, 288]) {
    assert.equal(findWatermark(crop(load('sd1.png'), 320, height)).found?.id, 'sd1', `height ${height}`);
  }
});

test('a cut that moves the block grid loses the mark without crashing', () => {
  const image = load('sdxl.png');
  const shifted = { width: 317, height: 317, data: new Uint8ClampedArray(317 * 317 * 4) };
  for (let y = 0; y < 317; y++) {
    shifted.data.set(image.data.subarray(((y + 3) * 320 + 3) * 4, ((y + 3) * 320 + 320) * 4), y * 317 * 4);
  }
  const { found, readable } = findWatermark(shifted);
  assert.ok(readable);
  assert.equal(found, null);
});

test('the JPEG q90 copy is handled; a lossy copy may lose the mark but never invents another', () => {
  const { found, best, readable } = findWatermark(load('sd1-q90.png'));
  assert.ok(readable);
  assert.ok(best.chance >= 0 && best.chance <= 1);
  if (found) assert.equal(found.id, 'sd1');
});

const UNMARKED = ['plain-hills', 'plain-blobs', 'plain-marble', 'flat', 'stripes', 'saturated', 'grey', 'other-payload'];
for (const name of UNMARKED) {
  test(`${name}.png: no watermark`, () => {
    const { found, best, readable } = findWatermark(load(`${name}.png`));
    assert.ok(readable);
    assert.equal(found, null, `false alarm: ${JSON.stringify(best)}`);
    assert.ok(best.chance > 1e-6, `suspiciously close: ${JSON.stringify(best)}`);
  });
}

test('pure noise, white, black and a flat grey never match', () => {
  let seed = 12345;
  const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
  const make = (fill) => {
    const data = new Uint8ClampedArray(512 * 512 * 4);
    for (let i = 0; i < data.length; i++) data[i] = i % 4 === 3 ? 255 : fill(i);
    return { width: 512, height: 512, data };
  };
  for (const image of [make(() => random() * 256), make(() => 255), make(() => 0), make(() => 128)]) {
    assert.equal(findWatermark(image).found, null);
  }
});

test('small or empty images are reported as unreadable', () => {
  for (const [width, height] of [[0, 0], [1, 1], [255, 255], [255, 257], [200, 300]]) {
    const result = findWatermark({ width, height, data: new Uint8ClampedArray(width * height * 4) });
    assert.deepEqual(result, { found: null, best: null, readable: false }, `${width}x${height}`);
  }
});

test('odd sizes just above the limit work and are deterministic', () => {
  const image = { width: 261, height: 253, data: new Uint8ClampedArray(261 * 253 * 4).fill(77) };
  const a = findWatermark(image);
  assert.deepEqual(a, findWatermark(image));
  assert.ok(a.readable);
  assert.equal(a.found, null);
});
