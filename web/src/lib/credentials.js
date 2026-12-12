// Content Credentials (C2PA): cryptographically signed provenance, read with the
// Content Authenticity Initiative's own library. Loaded on demand, since its
// WebAssembly is several megabytes and most files have no manifest.

import wasmSrc from '@contentauth/c2pa-web/resources/c2pa.wasm?url';

const AI_SOURCE = /\/(trainedAlgorithmicMedia|algorithmicMedia)$/;
const AI_EDIT = /\/(compositeWithTrainedAlgorithmicMedia|compositeSynthetic)$/;
const CAMERA = /\/(digitalCapture|computationalCapture)$/;

// Companies that say they add SynthID to what their tools make (DeepMind,
// December 2026). Their signature is a reason to run Google's check.
const SYNTHID_USERS = /google|openai|nvidia|kakao|heygen/i;

let sdk = null;
const load = () => {
  sdk ??= import('@contentauth/c2pa-web').then(async (m) => ({
    m,
    c2pa: await m.createC2pa({ wasmSrc }),
    // Without the official list anyone could sign as "a camera".
    context: new m.Context({
      verify: { verifyTrust: true },
      trust: { trustAnchors: new URL('/c2pa-trust-list.pem', window.location.href).href },
    }),
  }));
  return sdk;
};

/** Cheap scan for the marker every embedded manifest has, to avoid loading the SDK. */
export async function mayHaveCredentials(blob) {
  const needle = [0x63, 0x32, 0x70, 0x61]; // "c2pa"
  const step = 4 * 1024 * 1024;
  for (let at = 0; at < Math.min(blob.size, 256 * 1024 * 1024); at += step) {
    const bytes = new Uint8Array(await blob.slice(at, at + step + 3).arrayBuffer());
    for (let i = bytes.indexOf(needle[0]); i !== -1; i = bytes.indexOf(needle[0], i + 1)) {
      if (bytes[i + 1] === needle[1] && bytes[i + 2] === needle[2] && bytes[i + 3] === needle[3]) return true;
    }
  }
  return false;
}

function sourceTypes(manifest) {
  const found = [];
  for (const { data } of manifest?.assertions ?? []) {
    for (const action of data?.actions ?? []) {
      const type = action.digitalSourceType ?? action.parameters?.digitalSourceType;
      if (type) found.push(type);
    }
    if (data?.digitalSourceType) found.push(data.digitalSourceType);
  }
  return found;
}

/**
 * @returns {Promise<null | {valid, trusted, signer, tool, kind, usesSynthId, problems, time}>}
 * null when the file carries no manifest.
 */
export async function readCredentials(blob, type) {
  if (!(await mayHaveCredentials(blob))) return null;
  const { m, c2pa, context } = await load();
  const reader = await m.Reader.fromBlob(c2pa, type || blob.type, blob, context);
  if (!reader) return null;
  try {
    const store = await reader.manifestStore();
    const active = store.manifests?.[store.active_manifest];
    if (!active) return null;
    // An edited AI picture keeps the AI step in an ingredient's manifest.
    const all = Object.values(store.manifests ?? {});
    const types = all.flatMap(sourceTypes);
    const ownTypes = sourceTypes(active);
    const info = active.claim_generator_info?.[0];
    const signer = active.signature_info?.issuer ?? active.signature_info?.common_name ?? 'an unnamed signer';
    const failures = store.validation_results?.activeManifest?.failure ?? store.validation_status ?? [];
    const problems = failures.map((f) => f.code).filter((c) => c && c !== 'signingCredential.untrusted');
    return {
      valid: problems.length === 0,
      trusted: store.validation_state === 'Trusted',
      signer,
      tool: info ? [info.name, info.version].filter(Boolean).join(' ') : (active.claim_generator ?? ''),
      kind: types.some((t) => AI_SOURCE.test(t))
        ? ownTypes.some((t) => AI_SOURCE.test(t)) || all.length === 1 ? 'generated' : 'manipulated'
        : types.some((t) => AI_EDIT.test(t)) ? 'manipulated'
          : types.some((t) => CAMERA.test(t)) ? 'camera' : null,
      usesSynthId: SYNTHID_USERS.test(`${signer} ${info?.name ?? ''}`),
      problems,
      time: active.signature_info?.time ?? null,
    };
  } finally {
    await reader.free?.();
  }
}
