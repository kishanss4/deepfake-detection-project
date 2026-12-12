// Talks to the worker and knows which models exist.

let worker = null;
let nextId = 1;
const pending = new Map();

function start() {
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data: { id, progress, result, error } }) => {
    const call = pending.get(id);
    if (!call) return;
    if (progress !== undefined) return call.onProgress?.(progress);
    pending.delete(id);
    if (error) call.reject(new Error(error));
    else call.resolve(result);
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || 'The analysis engine could not start.');
    for (const call of pending.values()) call.reject(error);
    pending.clear();
    worker = null; // the next call starts a fresh one
  };
}

function call(task, payload, { onProgress, transfer = [] } = {}) {
  if (!worker) start();
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, task, payload }, transfer);
  });
}

let manifest = null;

/** models.json is written by ml/deepfake_detector/export_onnx.py. */
export function modelManifest() {
  manifest ??= fetch('/models/models.json').then((r) => {
    if (!r.ok) throw new Error('The models are missing from this deployment.');
    return r.json();
  });
  manifest.catch(() => {
    manifest = null;
  });
  return manifest;
}

export async function loadModels(onProgress) {
  const { models } = await modelManifest();
  await call('load', { models: Object.values(models) }, { onProgress });
  return models;
}

export async function inspect(image, options = {}) {
  const { models } = await modelManifest();
  // The pixels are copied, not transferred: the page still draws them.
  return call('inspect', { models, image: { data: image.data, width: image.width, height: image.height }, ...options });
}

export async function motion(embeddings) {
  const { models } = await modelManifest();
  return models.motion ? call('motion', { models, embeddings }) : null;
}
