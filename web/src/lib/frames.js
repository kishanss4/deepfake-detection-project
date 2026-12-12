// Getting pixels out of files, in the browser.

const CANNOT_DECODE = 'This browser cannot decode that video. Convert it to MP4 (H.264) and try again.';
const MAX_SIDE = 4096; // canvas memory limit on phones; larger pictures are scaled

export const MOMENTS = 8;
export const PAIR_GAP = 0.12; // seconds

/**
 * When to look at a video: MOMENTS places spread over it, and at each one two
 * frames a blink apart. The spread catches faces that come and go; the pairs
 * show whether things move the way a camera would have seen them.
 * ml/deepfake_detector/motion.py samples the same way.
 */
export function sampleTimes(duration) {
  const gap = Math.min(PAIR_GAP, duration / (MOMENTS * 2));
  return Array.from({ length: MOMENTS }, (_, i) => ((i + 0.5) * duration) / MOMENTS).flatMap((t) => [
    Math.max(0, t - gap / 2),
    Math.min(duration, t + gap / 2),
  ]);
}

export function toImageData(source, width, height) {
  const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
  const canvas = new OffscreenCanvas(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)));
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

/** A JPEG for display, as an object URL. */
export async function preview(image, maxHeight = 720) {
  const height = Math.min(maxHeight, image.height);
  const full = new OffscreenCanvas(image.width, image.height);
  full.getContext('2d').putImageData(image, 0, 0);
  const small = new OffscreenCanvas(Math.max(1, Math.round((image.width / image.height) * height)), height);
  const ctx = small.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(full, 0, 0, small.width, small.height);
  return URL.createObjectURL(await small.convertToBlob({ type: 'image/jpeg', quality: 0.85 }));
}

export async function readImage(blob) {
  let bitmap;
  try {
    // Orientation applied, colours untouched: what a viewer shows, unretouched.
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
  } catch {
    throw new Error('This browser cannot open that picture. Save it as JPEG, PNG or WebP and try again.');
  }
  const image = toImageData(bitmap, bitmap.width, bitmap.height);
  bitmap.close();
  return image;
}

const once = (target, event, failure, seconds) =>
  new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(() => reject(new Error(failure))), seconds * 1000);
    const ok = () => finish(resolve);
    const bad = () => finish(() => reject(new Error(failure)));
    function finish(then) {
      clearTimeout(timer);
      target.removeEventListener(event, ok);
      target.removeEventListener('error', bad);
      then();
    }
    target.addEventListener(event, ok);
    target.addEventListener('error', bad);
  });

async function openVideo(url) {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = url;
  if (video.readyState < 2) await once(video, 'loadeddata', CANNOT_DECODE, 30);
  if (!video.videoWidth) throw new Error(CANNOT_DECODE);
  if (!Number.isFinite(video.duration)) {
    // Recordings made in a browser have no duration until the end was visited.
    video.currentTime = 1e9;
    await once(video, 'seeked', CANNOT_DECODE, 30);
  }
  return video;
}

async function grab(video, time) {
  video.currentTime = time;
  await once(video, 'seeked', CANNOT_DECODE, 30);
  return toImageData(video, video.videoWidth, video.videoHeight);
}

function close(video) {
  video.removeAttribute('src');
  video.load();
}

/** Yields { time, image } for the sampled moments of a video. */
export async function* readVideo(url, every = 1) {
  const video = await openVideo(url);
  try {
    for (const time of sampleTimes(video.duration).filter((_, i) => i % every === 0)) {
      yield { time, image: await grab(video, time) };
    }
  } finally {
    close(video);
  }
}

export async function readFrame(url, time) {
  const video = await openVideo(url);
  try {
    return await grab(video, time);
  } finally {
    close(video);
  }
}

export async function sha256(blob) {
  if (blob.size > 1.5e9) return null; // would need the whole file in memory
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()));
  return [...digest].map((b) => b.toString(16).padStart(2, '0')).join('');
}
