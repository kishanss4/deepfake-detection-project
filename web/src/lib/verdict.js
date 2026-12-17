// Turns separate findings into one answer.
//
// The rule is deliberately simple enough to explain to a reader: signed and
// embedded evidence outranks statistics, statistics are calibrated, and the
// absence of evidence is never reported as proof that something is real.

export const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export const mean = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;

/** One calibrated probability from raw logits (metrics.py: pool + Platt scaling). */
export const probability = (logits, { scale, offset }) => sigmoid(mean(logits) * scale + offset);

// Bands of the calibrated probability. The middle one exists because a
// detector that always answers is wrong silently.
export const LIKELY = 0.9;
export const LEANING = 0.65;
export const UNLIKELY = 0.35;

export const band = (p) =>
  p >= LIKELY ? 'likely' : p >= LEANING ? 'leaning' : p > UNLIKELY ? 'unclear' : 'unlikely';

const HEADLINES = {
  generated: {
    proven: 'AI-generated',
    likely: 'Likely AI-generated',
    leaning: 'Possibly AI-generated',
  },
  manipulated: {
    proven: 'Edited with AI',
    likely: 'Likely a manipulated face',
    leaning: 'Possibly a manipulated face',
  },
};

/**
 * @param {Array<{id, status, direction, basis, strength, p?, finding, headlines?}>} evidence
 *   headlines: the evidence's own words for proven / likely / leaning (the voice says "AI voice")
 *   direction: "generated" | "manipulated" | "camera" | "broken" | null
 *   basis:     "signed" | "embedded" | "claimed" | "statistical" | "user"
 * @returns {{ level, kind, headline, reason, decidedBy, p }}
 *   level: "proven" | "likely" | "leaning" | "unclear" | "clear" | "captured"
 */
export function decide(evidence) {
  const found = evidence.filter((e) => e.status === 'found');
  const by = (basis) => found.find((e) => e.basis === basis && (e.direction === 'generated' || e.direction === 'manipulated'));

  // 1. Evidence that does not depend on a model's opinion.
  for (const basis of ['signed', 'embedded', 'user', 'claimed']) {
    const e = by(basis);
    if (e) {
      return {
        level: basis === 'claimed' ? 'likely' : 'proven',
        kind: e.direction,
        headline: (e.headlines ?? HEADLINES[e.direction])[basis === 'claimed' && e.direction === 'generated' ? 'likely' : 'proven'],
        reason: e.finding,
        decidedBy: [e.id],
        p: null,
      };
    }
  }

  // 2. Calibrated models. Either one is enough: a swapped face sits in an
  //    otherwise genuine video, so averaging the two would hide it.
  const models = evidence.filter((e) => e.basis === 'statistical' && typeof e.p === 'number').sort((a, b) => b.p - a.p);
  const broken = found.find((e) => e.direction === 'broken');
  const captured = found.find((e) => e.basis === 'signed' && e.direction === 'camera');
  // Models that see nothing cannot outweigh a seal that was broken.
  if (broken && !(models[0]?.p >= LEANING)) {
    return { level: 'unclear', kind: null, headline: 'Changed after signing', reason: `${broken.finding} What was changed cannot be told from the signature.`, decidedBy: [broken.id], p: models[0]?.p ?? null };
  }
  if (!models.length) {
    return captured
      ? { level: 'captured', kind: null, headline: 'Signed by a camera', reason: captured.finding, decidedBy: [captured.id], p: null }
      : { level: 'unclear', kind: null, headline: 'Not enough to go on', reason: 'None of the checks could run on this file.', decidedBy: [], p: null };
  }
  const top = models[0];
  const level = band(top.p);
  if (level === 'likely' || level === 'leaning') {
    return {
      level,
      kind: top.direction,
      headline: (top.headlines ?? HEADLINES[top.direction])[level],
      reason: captured
        ? `${top.finding} This contradicts the camera signature in the file, so look closer.`
        : top.finding,
      decidedBy: [top.id],
      p: top.p,
    };
  }
  if (level === 'unclear') {
    return {
      level: 'unclear',
      kind: null,
      headline: 'Inconclusive',
      reason: 'The models see something, but not enough to call it either way.',
      decidedBy: [top.id],
      p: top.p,
    };
  }
  return captured
    ? { level: 'captured', kind: null, headline: 'Signed by a camera', reason: captured.finding, decidedBy: [captured.id], p: top.p }
    : {
        level: 'clear',
        kind: null,
        headline: 'No signs of AI found',
        reason: 'Every check that could run came back clean. That is not proof: new generators can slip past.',
        decidedBy: models.map((m) => m.id),
        p: top.p,
      };
}
