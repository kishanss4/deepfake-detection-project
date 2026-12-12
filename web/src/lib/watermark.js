// Decoder for the open "dwtDct" invisible watermark that Stable Diffusion,
// SDXL and FLUX reference code put into their images.
//
// Port of imwatermark's EmbedMaxDct.decode. One subtlety: the encoder was fed
// 8-bit images by Stable Diffusion 1 but floating-point images by SDXL and
// FLUX, and OpenCV centres chroma at 128 for the former and at 0.5 for the
// latter. That changes which coefficient carries each bit, so both are tried.
//
// The mark survives lossless copies only. Finding it is strong evidence;
// not finding it means nothing.

const SCALE = 36;
const BLOCK = 4;

const bitsOf = (text) => [...text].map(Number);
const bitsOfAscii = (text) =>
  [...text].flatMap((ch) => [...ch.charCodeAt(0).toString(2).padStart(8, '0')].map(Number));

export const KNOWN_WATERMARKS = [
  {
    id: 'sd1',
    name: 'Stable Diffusion 1 reference code',
    bits: bitsOfAscii('StableDiffusionV1'),
  },
  {
    id: 'sdxl',
    name: 'Stable Diffusion XL',
    bits: bitsOf('101100111110110010010000011110111011000110011110'),
  },
  {
    // Written as a 48-digit constant upstream, but bin() drops two leading zeros.
    id: 'flux',
    name: 'FLUX.1 reference code',
    bits: bitsOf('1010101111111010000111100111001111010100101110'),
  },
];

/** Haar low-pass band of the U channel (2x2 sums / 2), centred on zero. */
function chromaLowBand({ data, width, height }) {
  const cols = Math.floor(width / 4) * 2;
  const rows = Math.floor(height / 4) * 2;
  const band = new Float32Array(cols * rows);
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      let sum = 0;
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const p = ((y * 2 + dy) * width + x * 2 + dx) * 4;
          const luma = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
          sum += 0.492 * (data[p + 2] - luma);
        }
      }
      band[y * cols + x] = sum / 2;
    }
  }
  return { band, cols, rows };
}

/** One 0/1 vote per 4x4 block, in the encoder's order. */
function blockVotes({ band, cols, rows }, offset) {
  const votes = [];
  for (let by = 0; by + BLOCK <= rows; by += BLOCK) {
    for (let bx = 0; bx + BLOCK <= cols; bx += BLOCK) {
      let best = -1;
      for (let i = 1; i < BLOCK * BLOCK; i++) {
        const v = Math.abs(band[(by + (i >> 2)) * cols + bx + (i & 3)] + offset);
        if (v > best) best = v;
      }
      votes.push(best % SCALE > SCALE / 2 ? 1 : 0);
    }
  }
  return votes;
}

/** P(at least k of n fair coin flips agree). */
export function chanceOf(k, n) {
  let term = 0.5 ** n;
  let total = 0;
  for (let i = 0; i <= n; i++) {
    if (i >= k) total += term;
    term = (term * (n - i)) / (i + 1);
  }
  return Math.min(1, total);
}

/**
 * Look for each known watermark.
 * @returns {{ found: null | {id, name, matched, total, chance}, best: object, readable: boolean }}
 */
export function findWatermark(image) {
  if (image.width * image.height < 256 * 256) return { found: null, best: null, readable: false };
  const low = chromaLowBand(image);
  let best = null;
  for (const offset of [256, 1]) {
    const votes = blockVotes(low, offset);
    for (const { id, name, bits } of KNOWN_WATERMARKS) {
      const n = bits.length;
      const ones = new Float64Array(n);
      const count = new Float64Array(n);
      votes.forEach((v, i) => {
        ones[i % n] += v;
        count[i % n] += 1;
      });
      let matched = 0;
      for (let i = 0; i < n; i++) matched += Number(ones[i] / count[i] > 127 / 255) === bits[i] ? 1 : 0;
      const chance = chanceOf(matched, n);
      if (!best || chance < best.chance) best = { id, name, matched, total: n, chance };
    }
  }
  // Six tests per image, and real photos do not flip fair coins: ask for a lot.
  return { found: best.chance < 1e-8 ? best : null, best, readable: true };
}
