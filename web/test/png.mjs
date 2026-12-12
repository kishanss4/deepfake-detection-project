// Just enough PNG reader for the test fixtures: 8-bit grey, RGB or RGBA,
// not interlaced, every row filter. Returns RGBA like canvas ImageData.

import { inflateSync } from 'node:zlib';

export function decodePng(bytes) {
  let at = 8;
  let header = null;
  const parts = [];
  while (at + 8 <= bytes.length) {
    const length = bytes.readUInt32BE(at);
    const type = bytes.toString('latin1', at + 4, at + 8);
    const body = bytes.subarray(at + 8, at + 8 + length);
    if (type === 'IHDR') header = { width: body.readUInt32BE(0), height: body.readUInt32BE(4), depth: body[8], color: body[9], interlace: body[12] };
    if (type === 'IDAT') parts.push(body);
    if (type === 'IEND') break;
    at += 12 + length;
  }
  const { width, height, depth, color, interlace } = header;
  const channels = { 0: 1, 2: 3, 6: 4 }[color];
  if (depth !== 8 || !channels || interlace) throw new Error('unsupported PNG');

  const raw = inflateSync(Buffer.concat(parts));
  const stride = width * channels;
  const rows = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x++) {
      const left = x >= channels ? rows[y * stride + x - channels] : 0;
      const up = y ? rows[(y - 1) * stride + x] : 0;
      const upLeft = y && x >= channels ? rows[(y - 1) * stride + x - channels] : 0;
      let predictor = 0;
      if (filter === 1) predictor = left;
      else if (filter === 2) predictor = up;
      else if (filter === 3) predictor = (left + up) >> 1;
      else if (filter === 4) {
        const p = left + up - upLeft;
        const pa = Math.abs(p - left);
        const pb = Math.abs(p - up);
        const pc = Math.abs(p - upLeft);
        predictor = pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
      } else if (filter !== 0) throw new Error(`bad filter ${filter}`);
      rows[y * stride + x] = (raw[y * (stride + 1) + 1 + x] + predictor) & 255;
    }
  }

  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const s = i * channels;
    data[i * 4] = rows[s];
    data[i * 4 + 1] = channels > 2 ? rows[s + 1] : rows[s];
    data[i * 4 + 2] = channels > 2 ? rows[s + 2] : rows[s];
    data[i * 4 + 3] = channels === 4 ? rows[s + 3] : 255;
  }
  return { width, height, data };
}

/** A copy of the top-left width x height corner. */
export function crop({ width, data }, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) out.set(data.subarray(y * width * 4, (y * width + w) * 4), y * w * 4);
  return { width: w, height: h, data: out };
}
