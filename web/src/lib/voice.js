// Sound for the voice expert: reading a recording, finding the speech in it,
// cutting it into the windows the model was trained on, and drawing it.
// The window rule mirrors ml/deepfake_detector/voice.py (windows).

export const RATE = 16_000;
export const WINDOW = 4 * RATE;
const HOP = WINDOW / 2;
const FRAME = 320; // 20 ms, for finding speech
const SPEECH_SHARE = 0.4; // of a window, before the model is asked about it
export const MOST = { full: 24, quick: 6 };
export const LARGEST_FILE = 512 * 1024 * 1024; // the whole file is read into memory to decode it

/** numpy.round: halves go to the even neighbour. Only for values >= 0. */
export const roundHalfEven = (x) => {
  const r = Math.round(x);
  return x % 1 === 0.5 && r % 2 ? r - 1 : r;
};

/** Where the windows start: evenly spread, half a window apart at the closest (voice.py: windows). */
export function windowStarts(length, most) {
  const span = Math.max(length, WINDOW) - WINDOW;
  const n = Math.min(most, 1 + Math.ceil(span / HOP));
  if (n === 1) return [0];
  const step = span / (n - 1);
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? span : roundHalfEven(i * step)));
}

/** A recording shorter than a window is repeated until it fills one, as in training. */
export function fill(wave) {
  if (wave.length >= WINDOW) return wave;
  const out = new Float32Array(WINDOW);
  for (let at = 0; at < WINDOW; at += Math.max(1, wave.length)) out.set(wave.subarray(0, Math.min(wave.length, WINDOW - at)), at);
  return out;
}

const percentile = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];

/**
 * Which 20 ms frames hold speech, by loudness: louder than the quiet parts of
 * the recording by a clear margin. Music and noise also count; the page says so.
 */
export function speechFrames(wave) {
  const n = Math.floor(wave.length / FRAME);
  const level = new Float32Array(n);
  for (let f = 0; f < n; f++) {
    let sum = 0;
    for (let i = f * FRAME; i < (f + 1) * FRAME; i++) sum += wave[i] * wave[i];
    level[f] = 10 * Math.log10(sum / FRAME + 1e-12);
  }
  const sorted = Float32Array.from(level).sort();
  const loud = n ? percentile(sorted, 0.95) : -120;
  // Above the quiet floor, but never above loud - 10 dB: a recording without pauses is all speech.
  const threshold = Math.max(-50, loud - 30, Math.min((n ? percentile(sorted, 0.1) : -120) + 6, loud - 10));
  const voiced = new Uint8Array(n);
  let count = 0;
  for (let f = 0; f < n; f++) if (level[f] > threshold) { voiced[f] = 1; count++; }
  return { voiced, share: n ? count / n : 0 };
}

/**
 * The windows to judge: the windows of voice.py over the whole recording,
 * without those that hold little speech. Returns starts in samples.
 */
export function pickWindows(wave, most) {
  const { voiced, share } = speechFrames(wave);
  const spoken = (start) => {
    const [a, b] = [Math.floor(start / FRAME), Math.min(voiced.length, Math.floor((start + WINDOW) / FRAME))];
    let count = 0;
    for (let f = a; f < b; f++) count += voiced[f];
    return count / Math.max(1, Math.min(WINDOW / FRAME, voiced.length - a));
  };
  const all = windowStarts(wave.length, Infinity);
  const keep = all.filter((s) => spoken(s) >= SPEECH_SHARE);
  if (keep.length === all.length) return { starts: windowStarts(wave.length, most), speech: share };
  if (keep.length <= most) return { starts: keep, speech: share };
  const step = (keep.length - 1) / (most - 1);
  return { starts: Array.from({ length: most }, (_, i) => keep[roundHalfEven(i * step)]), speech: share };
}

/** The windows as one array, ready for the worker. */
export function cut(wave, starts) {
  const out = new Float32Array(starts.length * WINDOW);
  starts.forEach((s, i) => out.set(wave.subarray(s, s + WINDOW), i * WINDOW));
  return out;
}

// ---------------------------------------------------------------------------
// Drawing

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const angle = (-2 * Math.PI) / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < size / 2; k++) {
        const [c, s] = [Math.cos(angle * k), Math.sin(angle * k)];
        const [a, b] = [start + k, start + k + size / 2];
        const tr = re[b] * c - im[b] * s;
        const ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

/**
 * Loudness of each frequency over time, 0 to 255, 80 dB of range.
 * data[column * bins + bin], bin 0 is the lowest frequency.
 */
export function spectrogram(wave, columns = 1200, size = 512) {
  const count = Math.max(1, Math.min(columns, Math.floor(wave.length / 160)));
  const bins = size / 2;
  const hann = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size));
  const db = new Float32Array(count * bins);
  const [re, im] = [new Float32Array(size), new Float32Array(size)];
  let top = -Infinity;
  for (let c = 0; c < count; c++) {
    const centre = Math.round(((c + 0.5) / count) * wave.length);
    for (let i = 0; i < size; i++) {
      const at = centre - size / 2 + i;
      re[i] = at >= 0 && at < wave.length ? wave[at] * hann[i] : 0;
      im[i] = 0;
    }
    fft(re, im);
    for (let b = 0; b < bins; b++) {
      const v = 10 * Math.log10(re[b] * re[b] + im[b] * im[b] + 1e-12);
      db[c * bins + b] = v;
      if (v > top) top = v;
    }
  }
  const data = new Uint8Array(count * bins);
  for (let i = 0; i < data.length; i++) data[i] = Math.round(255 * Math.min(1, Math.max(0, (db[i] - top + 80) / 80)));
  return { columns: count, bins, data };
}

// ---------------------------------------------------------------------------
// Reading

/** Mono, 16 kHz. The browser decodes the file and resamples it in one step. */
export async function decodeSound(file) {
  if (file.size > LARGEST_FILE) throw new Error('The file is too large to read its sound here.');
  const context = new OfflineAudioContext({ numberOfChannels: 1, length: 1, sampleRate: RATE });
  let buffer;
  try {
    buffer = await context.decodeAudioData(await file.arrayBuffer());
  } catch {
    throw new Error('This browser cannot read the sound of that file.');
  }
  const wave = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const channel = buffer.getChannelData(c);
    for (let i = 0; i < wave.length; i++) wave[i] += channel[i] / buffer.numberOfChannels;
  }
  return wave;
}

/** 75 → "1:15". */
export const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
