// Runs every check on one file and reports as it goes.

import { readCredentials } from './credentials.js';
import { inspect, loadModels, modelManifest, motion, voice as scoreVoice } from './engine.js';
import { MOMENTS, preview, readImage, readVideo, sha256 } from './frames.js';
import { readMetadata } from './metadata.js';
import { band, decide, LEANING, probability } from './verdict.js';
import { clock, cut, decodeSound, fill, MOST, pickWindows, RATE, spectrogram, WINDOW } from './voice.js';

export const isVideo = (file) => file.type.startsWith('video/') || /\.(mp4|m4v|mov|webm|mkv)$/i.test(file.name ?? '');
export const isImage = (file) => file.type.startsWith('image/') || /\.(jpe?g|png|webp|avif|gif|bmp)$/i.test(file.name ?? '');
export const isAudio = (file) => !isVideo(file) && (file.type.startsWith('audio/') || /\.(mp3|wav|m4a|aac|ogg|oga|opus|flac|weba)$/i.test(file.name ?? ''));
export const kindOf = (file) => (isVideo(file) ? 'video' : isAudio(file) ? 'sound' : 'picture');

const percent = (p) => `${Math.round(p * 100)}%`;

// ---------------------------------------------------------------------------
// Findings from the file itself

function credentialEvidence(c) {
  const base = {
    id: 'credentials',
    title: 'Content Credentials',
    limits: 'Most files have none, and a screenshot or a re-upload removes them. Absence says nothing.',
  };
  if (c?.error) return { ...base, status: 'skipped', finding: `The signed manifest could not be read: ${c.error}` };
  if (!c) return { ...base, status: 'clean', finding: 'The file carries no signed provenance.' };
  const details = [
    ['Signed by', c.signer],
    ['Made with', c.tool || 'not stated'],
    ['Signature', !c.valid ? 'broken' : c.trusted ? 'valid, signer on the C2PA trust list' : 'valid, signer not on the C2PA trust list'],
    ...(c.time ? [['Signed at', new Date(c.time).toLocaleString()]] : []),
    ...(c.problems.length ? [['Problems', c.problems.join(', ')]] : []),
  ];
  if (!c.valid) {
    return {
      ...base, status: 'found', direction: 'broken', basis: 'signed', details,
      finding: 'The signature does not match the file: it was changed after signing.',
    };
  }
  // Anyone can make a certificate and sign. Both lies are worth telling: "a
  // camera took this" to pass off a fake, and "AI made this" to discredit a
  // genuine recording. So only signers on the official list count as proof.
  if (c.kind === 'generated' || c.kind === 'manipulated') {
    const how = `${c.kind === 'generated' ? 'made' : 'edited'} with AI`;
    return {
      ...base, status: 'found', direction: c.kind, basis: c.trusted ? 'signed' : 'claimed', details,
      finding: c.trusted
        ? `${c.signer} signed this file as ${how}.`
        : `The file says it was ${how}. Its signer, ${c.signer}, is not on the official trust list, so this is a claim and not proof.`,
    };
  }
  if (c.kind === 'camera' && c.trusted) {
    return {
      ...base, status: 'found', direction: 'camera', basis: 'signed', details,
      finding: `Signed at capture. ${c.signer} vouches that it came from a camera and was not changed since.`,
    };
  }
  return {
    ...base, status: 'found', direction: null, basis: 'signed', details,
    finding: `Signed by ${c.signer}, without a statement on how it was made.`,
  };
}

function metadataEvidence({ findings, facts }) {
  const base = {
    id: 'metadata',
    title: 'Labels and metadata',
    limits: 'Anyone can remove or edit these fields. They are a claim, not proof.',
    details: facts,
  };
  const ai = findings.find((f) => f.kind === 'synthetic') ?? findings.find((f) => f.kind === 'edited');
  if (ai) {
    return {
      ...base, status: 'found', basis: 'claimed', direction: ai.kind === 'synthetic' ? 'generated' : 'manipulated',
      finding: `${ai.title}.`, details: [['Found', ai.detail], ...facts],
    };
  }
  const camera = findings.find((f) => f.kind === 'camera');
  if (camera) {
    return { ...base, status: 'found', basis: 'claimed', direction: 'camera', finding: `${camera.title}.`, details: [['Found', camera.detail], ...facts] };
  }
  return { ...base, status: 'clean', finding: facts.length ? 'Nothing here points to a generator.' : 'The metadata is empty, which is normal after sharing online.' };
}

function watermarkEvidence(w) {
  const base = {
    id: 'watermark',
    title: 'Open watermarks',
    limits: 'Only Stable Diffusion, SDXL and FLUX scripts add this mark, and recompression destroys it.',
  };
  if (!w || !w.readable) return { ...base, status: 'skipped', finding: 'The picture is too small to carry this kind of watermark.' };
  if (!w.found) return { ...base, status: 'clean', finding: 'No hidden Stable Diffusion, SDXL or FLUX watermark.' };
  return {
    ...base, status: 'found', direction: 'generated', basis: 'embedded',
    finding: `Hidden watermark of ${w.found.name}.`,
    details: [['Matching bits', `${w.found.matched} of ${w.found.total}`], ['Chance of a coincidence', w.found.chance.toExponential(1)]],
  };
}

export function synthIdEvidence(answer, credentials, sound = false) {
  const base = {
    id: 'synthid',
    title: 'SynthID watermark',
    limits: sound
      ? 'Only Google can read this watermark in sound, and only in sound its own tools made. So you run the check and record the answer here. Finding none proves nothing: other tools do not use it.'
      : 'Only Google and OpenAI can read this watermark, each in its own pictures. So you run the check and record the answer here. Finding none proves nothing: other tools do not use it, and heavy editing can remove it.',
  };
  const hint = credentials?.usesSynthId ? ` The credentials name ${credentials.signer}, which uses SynthID, so this check is worth running.` : '';
  if (answer === 'found') {
    return { ...base, status: 'found', direction: 'generated', basis: 'user', finding: 'You recorded that an official checker found a SynthID watermark.' };
  }
  if (answer === 'none') return { ...base, status: 'clean', finding: 'You recorded that the official checkers found no SynthID watermark.' };
  return { ...base, status: 'todo', finding: `Not checked yet.${hint}` };
}

// ---------------------------------------------------------------------------
// Findings from the models

function pictureEvidence(p, video) {
  const finding = video
    ? {
        likely: 'The frames carry the pixel patterns of an image generator.',
        leaning: 'The frames show some generator-like pixel patterns.',
        unclear: 'Ambiguous pixel patterns. Heavy compression or filters can cause this.',
        unlikely: 'The pixels look like they came from a camera.',
      }
    : {
        likely: 'The picture carries the pixel patterns of an image generator.',
        leaning: 'The picture shows some generator-like pixel patterns.',
        unclear: 'Ambiguous pixel patterns. Heavy compression or filters can cause this.',
        unlikely: 'The pixels look like they came from a camera.',
      };
  return {
    id: 'picture', title: 'Generated pixels', status: p >= LEANING ? 'found' : 'clean',
    direction: 'generated', basis: 'statistical', p,
    finding: finding[band(p)],
    limits: 'Trained on known generators. A brand-new one, or a tiny edited area, can pass unnoticed.',
    details: [['Calibrated probability', percent(p)]],
  };
}

function motionEvidence(p) {
  return {
    id: 'motion', title: 'Motion', status: p >= LEANING ? 'found' : 'clean', direction: 'generated', basis: 'statistical', p,
    finding: {
      likely: 'The frames change the way generated video does.',
      leaning: 'Some changes between frames look generated.',
      unclear: 'The motion is ambiguous.',
      unlikely: 'The frames change the way filmed video does.',
    }[band(p)],
    limits: 'Looks at eight moments of the video. A short generated insert between them would be missed.',
    details: [['Calibrated probability', percent(p)]],
  };
}

function faceEvidence(faces, tooSmall, calibration, frames) {
  const base = {
    id: 'face', title: 'Face manipulation', direction: 'manipulated', basis: 'statistical',
    limits: 'Judges the largest face in video, up to six in a picture. Beauty filters can look like manipulation.',
  };
  if (!faces.length) {
    return {
      ...base, status: 'skipped', basis: null,
      finding: tooSmall ? 'There are faces, but they are too small to examine.' : 'No face to examine.',
    };
  }
  // In a video all crops are one person over time. In a picture they are
  // different people, and one swapped face is enough.
  const p = frames > 1 ? probability(faces.map((f) => f.logit), calibration) : Math.max(...faces.map((f) => probability([f.logit], calibration)));
  return {
    ...base, p, status: p >= LEANING ? 'found' : 'clean',
    finding: {
      likely: 'The face shows traces of a swap or an animation.',
      leaning: 'The face has some traces that fit a swap or an animation.',
      unclear: 'The face is ambiguous.',
      unlikely: 'No traces of a swap or an animation in the face.',
    }[band(p)],
    details: [['Calibrated probability', percent(p)], [frames > 1 ? 'Frames with a face' : 'Faces examined', String(faces.length)]],
  };
}

const VOICE_HEADLINES = { proven: 'AI-generated voice', likely: 'Likely an AI voice', leaning: 'Possibly an AI voice' };

/** Probability of each judged window, for the drawing and the details. */
export const voiceStretches = (voice, calibration) =>
  (voice?.windows ?? []).map((w) => ({ ...w, p: probability([w.logit], calibration) }));

function voiceEvidence(voice, model, sound) {
  const base = {
    id: 'voice', title: 'Synthetic voice', direction: 'generated', basis: 'statistical', headlines: VOICE_HEADLINES,
    limits: 'Trained on many synthesisers, voice converters and languages. A brand-new voice clone can pass, and music, singing, '
      + 'heavy noise or echo can confuse it. Judges up to 24 stretches of 4 seconds that hold speech.',
  };
  if (!model) return sound ? { ...base, status: 'skipped', basis: null, finding: 'The voice check is not part of this release yet.' } : null;
  if (voice.error) return { ...base, status: 'skipped', basis: null, finding: sound ? `${voice.error}` : 'The video has no sound track this browser can read.' };
  if (!voice.done) return null; // still listening
  if (!voice.windows.length) {
    return { ...base, status: 'skipped', basis: null, finding: 'No speech to examine. The check judges voices, not music or silence.' };
  }
  const p = probability(voice.windows.map((w) => w.logit), model.calibration);
  const worst = voiceStretches(voice, model.calibration).reduce((a, b) => (b.p > a.p ? b : a));
  return {
    ...base, p, status: p >= LEANING ? 'found' : 'clean',
    finding: {
      likely: 'The voice carries the traces of speech synthesis or voice cloning.',
      leaning: 'Parts of the voice sound synthesised.',
      unclear: 'The voice is ambiguous. Noise, music or heavy compression can cause this.',
      unlikely: 'No traces of speech synthesis in the voice.',
    }[band(p)],
    details: [
      ['Calibrated probability', percent(p)],
      ['Stretches judged', `${voice.windows.length} of 4 s`],
      ['Speech in the recording', percent(voice.speech)],
      ...(voice.windows.length > 1 ? [['Most suspicious stretch', `${clock(worst.start)} to ${clock(worst.start + WINDOW / RATE)}, ${percent(worst.p)}`]] : []),
    ],
  };
}

/** Evidence and verdict from everything gathered so far. */
export function assess({ raw, models, video, sound = false, synthId }) {
  const evidence = [];
  if (raw.credentials !== undefined) evidence.push(credentialEvidence(raw.credentials));
  if (raw.metadata) evidence.push(metadataEvidence(raw.metadata));
  if (raw.watermark !== undefined && !video && !sound) evidence.push(watermarkEvidence(raw.watermark));
  evidence.push(synthIdEvidence(synthId, raw.credentials, sound));
  if (raw.voice && (models || raw.voice.error)) {
    const e = voiceEvidence(raw.voice, models?.voice, sound);
    if (e) evidence.push(e);
  }
  if (raw.frames.length && models) {
    const logits = raw.frames.map((f) => f.views[0].logit);
    evidence.push(pictureEvidence(video
      ? probability(logits, models.synthetic.videoCalibration ?? models.synthetic.calibration)
      : probability(logits, models.synthetic.calibration), video));
    if (typeof raw.motion === 'number') evidence.push(motionEvidence(probability([raw.motion], models.motion.calibration)));
    evidence.push(faceEvidence(raw.frames.flatMap((f) => f.faces), raw.frames.some((f) => f.facesTooSmall), models.face.calibration, video ? raw.frames.length : 1));
  }
  return { evidence, verdict: decide(evidence) };
}

/**
 * Examine a file. `onUpdate(patch)` receives partial results; the returned
 * promise resolves with the complete record. `signal` stops between frames.
 */
/**
 * Listens to the speech in a recording: finds it, then judges up to `most`
 * windows of it. The voice model is fetched only when there is speech.
 */
async function listen(wave, { raw, update, stop, most, models }) {
  const source = fill(wave);
  const { starts, speech } = pickWindows(source, most);
  raw.voice = { ...raw.voice, speech, windows: [], done: false };
  update({});
  if (starts.length && models.voice) {
    update({ step: 'Loading the voice model…', progress: 0 });
    await loadModels((progress) => update({ step: 'Loading the voice model…', progress }), ['voice']);
    stop();
    const logits = await scoreVoice(cut(source, starts), (progress) => update({ step: `Listening to ${starts.length} stretches of speech…`, progress }));
    raw.voice = { ...raw.voice, windows: starts.map((s, i) => ({ start: s / RATE, logit: logits[i] })) };
  }
  raw.voice = { ...raw.voice, done: true };
  update({});
}

export async function examine(file, { onUpdate = () => {}, signal, quick = false } = {}) {
  const video = isVideo(file);
  const sound = isAudio(file);
  if (!video && !sound && !isImage(file)) {
    throw new Error('That is not a picture, a video or a recording. Use JPEG, PNG, WebP, AVIF, MP4, MOV, WebM, MP3, WAV, M4A, OGG or FLAC.');
  }
  if (!file.size) throw new Error('That file is empty. Choose another one.');
  const stop = () => {
    if (signal?.aborted) throw new DOMException('Stopped', 'AbortError');
  };

  const raw = { frames: [] };
  const thumbs = [];
  const update = (patch) => onUpdate({ raw: { ...raw }, thumbs: [...thumbs], ...patch });

  let hash = null;
  const fileChecks = Promise.all([
    sha256(file).then((value) => { hash = value; update({ hash }); }),
    readMetadata(file).catch(() => ({ findings: [], facts: [] })).then((m) => { raw.metadata = m; update({}); }),
    readCredentials(file, file.type).catch((e) => ({ error: e.message })).then((c) => { raw.credentials = c; update({}); }),
  ]);

  const most = quick ? MOST.quick : MOST.full;
  if (sound) {
    // Decoding and the model manifest do not wait for each other.
    update({ step: 'Reading the sound…', progress: null });
    const [wave, { models }] = await Promise.all([decodeSound(file), modelManifest()]);
    stop();
    raw.voice = { duration: wave.length / RATE, drawing: spectrogram(wave) };
    update({ models });
    await listen(wave, { raw, update, stop, most, models });
    await fileChecks;
    stop();
    update({ step: null, progress: 1, models, hash });
    return { raw, thumbs, models, hash, video, sound };
  }

  update({ step: 'Loading the models…', progress: 0 });
  const models = await loadModels((progress) => update({ step: 'Loading the models…', progress }));
  stop();

  const url = video ? URL.createObjectURL(file) : null;
  try {
    if (video) {
      const every = quick ? 4 : 1;
      const expected = (MOMENTS * 2) / every;
      for await (const { time, image } of readVideo(url, every)) {
        stop();
        update({ step: `Examining frame ${raw.frames.length + 1} of ${expected}…`, progress: raw.frames.length / expected });
        const [result, thumb] = await Promise.all([inspect(image), quick ? null : preview(image)]);
        raw.frames.push({ time, width: image.width, height: image.height, ...result });
        if (thumb) thumbs.push(thumb);
        update({ models });
      }
      if (!quick) {
        const embeddings = raw.frames.map((f) => f.views[0].embedding).filter(Boolean);
        if (embeddings.length === raw.frames.length) raw.motion = (await motion(embeddings))?.logit;
      }
      if (models.voice) {
        update({ step: 'Reading the sound track…', progress: null });
        const wave = await decodeSound(file).catch((e) => {
          raw.voice = { error: e.message };
          return null;
        });
        stop();
        if (wave) {
          raw.voice = { duration: wave.length / RATE, drawing: quick ? null : spectrogram(wave) };
          await listen(wave, { raw, update, stop, most, models });
        }
      }
    } else {
      const image = await readImage(file);
      stop();
      update({ step: 'Examining the picture…', progress: 0.5 });
      const result = await inspect(image, { thorough: !quick, watermark: true });
      raw.watermark = result.watermark;
      raw.frames.push({ time: 0, width: image.width, height: image.height, ...result });
    }
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
  await fileChecks;
  stop();
  update({ step: null, progress: 1, models, hash });
  return { raw, thumbs, models, hash, video, sound };
}

// ---------------------------------------------------------------------------
// Stress test: does the answer survive what the internet does to files?

const reencode = async (canvas, quality) => createImageBitmap(await canvas.convertToBlob({ type: 'image/jpeg', quality }));

async function damaged(image, { scale = 1, quality, blur }) {
  const source = new OffscreenCanvas(image.width, image.height);
  source.getContext('2d').putImageData(image, 0, 0);
  const canvas = new OffscreenCanvas(Math.max(64, Math.round(image.width * scale)), Math.max(64, Math.round(image.height * scale)));
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  if (blur) ctx.filter = `blur(${blur}px)`;
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  if (quality) {
    const bitmap = await reencode(canvas, quality);
    ctx.filter = 'none';
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
  }
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

export const STRESS = [
  { name: 'Original', how: 'as you dropped it' },
  { name: 'Shared once', how: 'JPEG quality 75', quality: 0.75 },
  { name: 'Shared often', how: 'half size, JPEG quality 50', scale: 0.5, quality: 0.5 },
  { name: 'Thumbnail', how: 'a quarter of the size', scale: 0.25, quality: 0.8 },
  { name: 'Softened', how: 'slight blur', blur: 1.5 },
];

/** Scores the damaged copies one by one: yields { name, how, picture, face }. */
export async function* stressTest(image) {
  const { models } = await modelManifest();
  for (const recipe of STRESS) {
    const result = await inspect(recipe.name === 'Original' ? image : await damaged(image, recipe));
    yield {
      name: recipe.name,
      how: recipe.how,
      picture: probability([result.views[0].logit], models.synthetic.calibration),
      face: result.faces.length ? probability([result.faces[0].logit], models.face.calibration) : null,
    };
  }
}
