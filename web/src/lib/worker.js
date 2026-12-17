// Runs the neural networks off the main thread, so the page stays responsive.

import * as ort from 'onnxruntime-web/wasm';
import loaderUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { align, classifierInput, decodeFaces, detectorInput, eyeDistance, DET_SIZE, INPUT_SIZE, MIN_EYE_DISTANCE } from './faces.js';
import { coveringViews, centreView, VIEW_SIZE } from './synthetic.js';
import { WINDOW } from './voice.js';
import { findWatermark } from './watermark.js';

// The loader must be a file of its own: the runtime starts its threads from the
// script it lives in, and inside a bundle that would be this worker, which never
// answers. Loading would then hang without an error.
ort.env.wasm.wasmPaths = { mjs: loaderUrl, wasm: wasmUrl };
// Threads need cross-origin isolation (headers in vercel.json and vite.config.js).
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency ?? 2) - 1)) : 1;

const CACHE = 'models-v1';
const sessions = new Map();

/** Download with progress; keeps a copy so the second visit works offline. */
async function fetchModel({ url, bytes }, onProgress) {
  const cache = await caches.open(CACHE).catch(() => null);
  const hit = await cache?.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${url} (${response.status}). Check the connection and reload the page.`);
  const reader = response.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    onProgress(received, bytes);
  }
  const blob = new Blob(parts);
  await cache?.put(url, new Response(blob)).catch(() => {}); // a full disk must not stop the analysis
  return new Uint8Array(await blob.arrayBuffer());
}

function session(model, onProgress) {
  if (!sessions.has(model.url)) {
    const loading = fetchModel(model, onProgress).then((buffer) =>
      ort.InferenceSession.create(buffer, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }),
    );
    loading.catch(() => sessions.delete(model.url)); // allow a retry
    sessions.set(model.url, loading);
  }
  return sessions.get(model.url);
}

const run = async (s, data, size) => s.run({ [s.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, size, size]) });

async function findFaces(models, image, progress) {
  const detector = await session(models.detector, progress);
  const { input, scale } = detectorInput(image);
  const raw = await run(detector, input, DET_SIZE);
  const flat = Object.fromEntries(Object.entries(raw).map(([name, t]) => [name, t.data]));
  return decodeFaces(flat, scale);
}

const tasks = {
  async load({ models }, progress) {
    const total = models.reduce((sum, m) => sum + m.bytes, 0);
    const got = models.map(() => 0);
    let shown = 0;
    await Promise.all(models.map((m, i) => session(m, (n) => {
      got[i] = n;
      const now = Math.floor((got.reduce((a, b) => a + b, 0) / total) * 100);
      if (now > shown) progress(Math.min(1, (shown = now) / 100)); // each message redraws the page
    })));
  },

  /** Score one picture or frame with every expert. */
  async inspect({ models, image, thorough, watermark, faceOnly }) {
    const out = { faces: [], views: [] };
    if (watermark) out.watermark = findWatermark(image);

    const faces = await findFaces(models, image, () => {});
    const usable = faces.filter((f) => eyeDistance(f) >= MIN_EYE_DISTANCE);
    if (usable.length) {
      const net = await session(models.face, () => {});
      for (const face of usable.slice(0, thorough ? 6 : 1)) {
        const result = await run(net, classifierInput(align(image, face.landmarks)), INPUT_SIZE);
        out.faces.push({ box: face.box, logit: result.logit.data[0] });
      }
    }
    out.facesTooSmall = faces.length - usable.length;
    if (faceOnly) return out;

    const net = await session(models.synthetic, () => {});
    const views = thorough ? coveringViews(image) : [{ input: centreView(image), box: null }];
    for (const { input, box } of views) {
      const result = await run(net, input, VIEW_SIZE);
      out.views.push({ box, logit: result.logit.data[0], embedding: result.embedding ? Array.from(result.embedding.data) : null, map: result.map ? Array.from(result.map.data) : null });
    }
    return out;
  },

  /** Score speech, one window at a time: the progress shows, and memory stays small. */
  async voice({ models, windows }, progress) {
    const net = await session(models.voice, () => {});
    const logits = [];
    for (let at = 0; at < windows.length; at += WINDOW) {
      const result = await net.run({ [net.inputNames[0]]: new ort.Tensor('float32', windows.subarray(at, at + WINDOW), [1, WINDOW]) });
      logits.push(result.logit.data[0]);
      progress(logits.length / (windows.length / WINDOW));
    }
    return logits;
  },

  /** Score a video from the embeddings of its frames. */
  async motion({ models, embeddings }) {
    const net = await session(models.motion, () => {});
    const [n, d] = [embeddings.length, embeddings[0].length];
    const data = new Float32Array(n * d);
    embeddings.forEach((e, i) => data.set(e, i * d));
    const result = await net.run({ [net.inputNames[0]]: new ort.Tensor('float32', data, [1, n, d]) });
    return { logit: result.logit.data[0] };
  },
};

self.onmessage = async ({ data: { id, task, payload } }) => {
  try {
    const result = await tasks[task](payload, (fraction) => self.postMessage({ id, progress: fraction }));
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: error?.message ?? String(error) });
  }
};
