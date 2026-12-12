// A portrait engraved the way banknotes are: parallel lines that swell where the
// face is dark. The head is a height field, lit from the upper left.
//
// Coordinates: x from -1 to 1, y from -1.25 (top) to 1.25 (bottom).

const gauss = (x, y, cx, cy, rx, ry) => Math.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2));
const ramp = (a, b, v) => {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const dome = (x, y, cx, cy, rx, ry, depth) => {
  const r = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
  return r < 1 ? depth * Math.sqrt(1 - r) : 0;
};

const jaw = (y) => 0.56 - 0.2 * ramp(0.05, 0.75, y);

const hairline = (x) => -0.62 + 0.5 * Math.abs(x) ** 1.7 - 0.12 * gauss(x, 0, 0.16, 0, 0.16, 1);
const isHair = (x, y) => {
  const cap = ((x / 0.68) ** 2 + ((y + 0.33) / 0.72) ** 2) < 1;
  const sides = Math.abs(x) > 0.47 && y > -0.5 && y < 0.42 - 0.2 * Math.abs(x);
  return cap && (y < hairline(x) || sides);
};

function height(x, y) {
  let z = Math.max(
    dome(x, y, 0, -0.12, jaw(y), 0.8, 0.62),
    y > 0.3 ? dome(x, 0, 0, 0, 0.27, 1, 0.3) : 0,
    dome(x, y, 0, 1.45, 1.05, 0.66, 0.42),
  );
  if (isHair(x, y)) z = Math.max(z, dome(x, y, 0, -0.33, 0.7, 0.74, 0.72));
  // Brow, sockets, eyeballs, nose, cheeks, lips and chin.
  const m = Math.abs(x);
  z += 0.035 * gauss(m, y, 0.2, -0.3, 0.16, 0.05);
  z -= 0.085 * gauss(m, y, 0.2, -0.17, 0.13, 0.08);
  z += 0.05 * gauss(m, y, 0.205, -0.16, 0.075, 0.045);
  z += 0.15 * Math.exp(-((x / 0.06) ** 2)) * ramp(-0.28, 0.1, y) * (1 - ramp(0.11, 0.17, y));
  z += 0.05 * gauss(m, y, 0.07, 0.1, 0.045, 0.045);
  z += 0.045 * gauss(m, y, 0.3, 0.05, 0.13, 0.14);
  z += 0.05 * gauss(x, y, 0, 0.275, 0.14, 0.035) + 0.055 * gauss(x, y, 0, 0.355, 0.12, 0.04);
  z -= 0.04 * gauss(x, y, 0, 0.445, 0.13, 0.035);
  z += 0.06 * gauss(x, y, 0, 0.56, 0.14, 0.08);
  return z;
}

/** How much ink a spot needs, 0 to 1. */
function ink(x, y) {
  const e = 0.006;
  const z = height(x, y);
  if (z <= 0) return 0.13; // background tint
  const nx = (height(x - e, y) - height(x + e, y)) / (2 * e);
  const ny = (height(x, y - e) - height(x, y + e)) / (2 * e);
  const light = (nx * -0.42 + ny * -0.42 + 0.8) / Math.hypot(nx, ny, 1);
  let dark = 0.9 - 0.92 * Math.max(0, light);
  const m = Math.abs(x);
  if (isHair(x, y)) {
    dark = 0.62 + 0.3 * Math.sin(38 * x + 16 * y * Math.sign(x || 1) + 6 * x * y) * 0.6 + 0.2 * dark;
  } else if (dome(x, y, 0, 1.45, 1.05, 0.66, 1) > 0 && (m > 0.27 || y > 0.86 + 0.9 * m)) {
    dark = 0.55 + 0.4 * dark; // coat, with an open collar
  }
  // Drawn features: brows, lids, irises, nostrils, the line of the mouth.
  const browY = -0.315 + 0.35 * (m - 0.2) ** 2 * 4;
  dark += 0.7 * gauss(m, y, 0.215, browY, 0.115, 0.024);
  dark += 0.85 * gauss(m, y, 0.205, -0.195 + 1.9 * (m - 0.205) ** 2, 0.095, 0.016);
  dark += 1.1 * gauss(m, y, 0.203, -0.16, 0.032, 0.034);
  dark -= 0.4 * gauss(m, y, 0.15, -0.158, 0.024, 0.02) + 0.4 * gauss(m, y, 0.257, -0.158, 0.024, 0.02);
  dark += 0.5 * gauss(m, y, 0.055, 0.15, 0.028, 0.014);
  dark -= 0.16 * gauss(x, y, -0.02, 0.36, 0.3, 0.16);
  dark += 1.05 * gauss(x, y, 0, 0.312 + 0.25 * x * x, 0.14, 0.014);
  dark += 0.38 * gauss(x, y, 0, 0.279, 0.115, 0.024) + 0.22 * gauss(x, y, 0, 0.35, 0.1, 0.026);
  return Math.min(0.98, Math.max(0.05, dark));
}

/** The area a face swap replaces: brows to chin. */
export const inMask = (x, y) => (x / 0.375) ** 2 + ((y - 0.07) / 0.53) ** 2 < 1;

export const MASK = { cx: 0, cy: 0.07, rx: 0.375, ry: 0.53 };

/**
 * Closed outlines of the swelling lines.
 * @param vertical  lines run top to bottom instead of left to right
 * @param glow      ink that shines: thick where the face is light
 * @param keep      (x, y) => boolean, where the lines may be drawn
 */
export function engrave({ vertical = false, gap = 0.0175, glow = false, keep = () => true } = {}) {
  const [along, across] = vertical ? [1.25, 1] : [1, 1.25];
  const step = 0.0125;
  let d = '';
  for (let v = -across; v <= across; v += gap) {
    let top = [];
    let bottom = [];
    const flush = () => {
      if (top.length > 2) d += `M${top.join('L')}L${bottom.reverse().join('L')}Z`;
      top = [];
      bottom = [];
    };
    for (let u = -along; u <= along + 1e-9; u += step) {
      const [x, y] = vertical ? [v, u] : [u, v];
      if (!keep(x, y)) { flush(); continue; }
      // Lines bulge with the form, which is what makes an engraving look round.
      const lift = 0.06 * height(x, y);
      const half = (glow && height(x, y) > 0 ? Math.max(0.07, 0.94 - ink(x, y)) : ink(x, y)) * gap * 0.5;
      const at = (offset) => {
        const [px, py] = vertical ? [x + offset - lift * x, y] : [x, y - lift + offset];
        return `${(px * 100).toFixed(1)} ${(py * 100).toFixed(1)}`;
      };
      top.push(at(-half));
      bottom.push(at(half));
    }
    flush();
  }
  return d;
}
