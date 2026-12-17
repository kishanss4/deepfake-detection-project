// The exportable record of an examination: enough for someone else to repeat it.

import { modelManifest } from './engine.js';

export const SCHEMA = 'underlight-case/1';

export async function caseFile({ file, record, evidence, verdict, stress }) {
  const { version, models } = await modelManifest();
  return {
    schema: SCHEMA,
    createdAt: new Date().toISOString(),
    file: { name: file.name, bytes: file.size, type: file.type, modified: new Date(file.lastModified).toISOString(), sha256: record.hash },
    verdict,
    evidence: evidence.map(({ id, title, status, direction, basis, p, finding, limits, details }) => ({
      id, title, status, direction: direction ?? null, basis: basis ?? null, probability: p ?? null, finding, limits,
      details: Object.fromEntries(details ?? []),
    })),
    frames: record.raw.frames.map((f) => ({
      seconds: f.time, width: f.width, height: f.height,
      pictureLogit: f.views[0].logit,
      faces: f.faces.map(({ box, logit }) => ({ box: box.map(Math.round), logit })),
    })),
    voice: record.raw.voice?.done
      ? { seconds: record.raw.voice.duration, speechShare: record.raw.voice.speech, windowSeconds: 4, windows: record.raw.voice.windows }
      : null,
    stressTest: stress ?? null,
    method: {
      modelRelease: version,
      models: Object.fromEntries(Object.entries(models).map(([name, m]) => [name, { file: m.url, sha256: m.sha256, calibration: m.calibration ?? null }])),
      browser: navigator.userAgent,
    },
    notice: 'Automated estimate. Not proof of origin or authorship. Absence of findings does not show that a file is authentic.',
  };
}
