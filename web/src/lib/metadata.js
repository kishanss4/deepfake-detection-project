// What a file says about itself: generator settings left by image tools, the
// standard "digital source type" label, China's mandatory AIGC label, camera
// data, and encoder names. All of it can be stripped or forged, and the
// findings say so.

import exifr from 'exifr';

// Not TextDecoder('latin1'): that label means windows-1252, which turns the
// PNG signature byte 0x89 into another character.
const latin1 = {
  decode(bytes) {
    let out = '';
    for (let i = 0; i < bytes.length; i += 8192) out += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return out;
  },
};
const utf8 = new TextDecoder('utf-8');

const MAX_BOX = 16 * 1024 * 1024;

/** Tools whose name in a metadata field identifies a generator. */
const GENERATORS = [
  [/stable[\s_-]?diffusion|sdxl|automatic1111|\ba1111\b/i, 'Stable Diffusion'],
  [/comfyui/i, 'ComfyUI'],
  [/invokeai/i, 'InvokeAI'],
  [/novelai/i, 'NovelAI'],
  [/midjourney/i, 'Midjourney'],
  [/dall[\s·-]?e|gpt[\s-]?image|chatgpt|openai|\bsora\b/i, 'OpenAI'],
  [/made with google ai|imagen|gemini|nano banana|\bveo\b/i, 'Google AI'],
  [/firefly/i, 'Adobe Firefly'],
  [/\bflux[.\s-]?[12]|black forest labs/i, 'FLUX'],
  [/ideogram/i, 'Ideogram'],
  [/leonardo\.ai/i, 'Leonardo'],
  [/runway/i, 'Runway'],
  [/\bkling\b|kuaishou/i, 'Kling'],
  [/\bpika\b/i, 'Pika'],
  [/hailuo|minimax/i, 'MiniMax'],
  [/seedream|seedance|jimeng|dreamina/i, 'ByteDance Seed'],
  [/heygen/i, 'HeyGen'],
  [/synthesia/i, 'Synthesia'],
];

// IPTC NewsCodes, http://cv.iptc.org/newscodes/digitalsourcetype/
const SOURCE_TYPES = {
  trainedAlgorithmicMedia: ['synthetic', 'labelled as created by generative AI'],
  compositeWithTrainedAlgorithmicMedia: ['edited', 'labelled as edited with generative AI'],
  compositeSynthetic: ['edited', 'labelled as a composite that includes synthetic parts'],
  algorithmicMedia: ['synthetic', 'labelled as made purely by an algorithm'],
  digitalCapture: ['camera', 'labelled as captured by a digital camera'],
  computationalCapture: ['camera', 'labelled as captured by a computational camera, such as a phone'],
};

export const matchGenerator = (text) => GENERATORS.find(([re]) => re.test(text))?.[1] ?? null;

export function sourceTypeOf(text) {
  // Every mention counts: rdf:resource="..." puts another word before the value.
  const pattern = /digitalsourcetype[/"'>:=\s]+(?:https?:\/\/cv\.iptc\.org\/newscodes\/digitalsourcetype\/)?([A-Za-z]+)/gi;
  for (const [, word] of text.matchAll(pattern)) if (SOURCE_TYPES[word]) return word;
  return null;
}

async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Text chunks of a PNG as [keyword, text] pairs. */
export async function pngText(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = [];
  let at = 8;
  while (at + 12 <= bytes.length) {
    const length = view.getUint32(at);
    const type = latin1.decode(bytes.subarray(at + 4, at + 8));
    const body = bytes.subarray(at + 8, at + 8 + length);
    if (type === 'tEXt' || type === 'zTXt' || type === 'iTXt') {
      const end = body.indexOf(0);
      const key = latin1.decode(body.subarray(0, end));
      try {
        if (type === 'tEXt') out.push([key, latin1.decode(body.subarray(end + 1))]);
        else if (type === 'zTXt') out.push([key, latin1.decode(await inflate(body.subarray(end + 2)))]);
        else {
          const compressed = body[end + 1] === 1;
          let p = body.indexOf(0, end + 3) + 1; // language tag
          p = body.indexOf(0, p) + 1; // translated keyword
          const text = body.subarray(p);
          out.push([key, utf8.decode(compressed ? await inflate(text) : text)]);
        }
      } catch {
        out.push([key, '']); // damaged chunk: the keyword alone can still tell
      }
    }
    if (type === 'IEND') break;
    at += 12 + length;
  }
  return out;
}

/** EXIF and XMP payloads of a WebP file. */
function webpChunks(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = {};
  let at = 12;
  while (at + 8 <= bytes.length) {
    const type = latin1.decode(bytes.subarray(at, at + 4)).trim();
    const length = view.getUint32(at + 4, true);
    if (type === 'EXIF' || type === 'XMP') out[type] = bytes.subarray(at + 8, at + 8 + length);
    at += 8 + length + (length & 1);
  }
  return out;
}

/** Readable text of the metadata boxes of an MP4/MOV, without loading the media. */
async function mp4Text(blob) {
  let text = '';
  let at = 0;
  while (at + 16 <= blob.size) {
    const head = new DataView(await blob.slice(at, at + 16).arrayBuffer());
    let size = head.getUint32(0);
    const type = String.fromCharCode(...[4, 5, 6, 7].map((i) => head.getUint8(i)));
    if (size === 1) size = Number(head.getBigUint64(8));
    if (size === 0) size = blob.size - at;
    if (size < 8) break;
    if (type !== 'mdat' && size <= MAX_BOX) {
      text += latin1.decode(new Uint8Array(await blob.slice(at, at + size).arrayBuffer()));
    }
    at += size;
  }
  return text;
}

const printable = (s, max = 600) => s.replace(/[^\x20-\x7e\u00a0-\uffff\n]+/g, ' ').trim().slice(0, max);

/**
 * @param {Blob} blob
 * @returns {Promise<{findings: Array<{kind, strength, title, detail}>, facts: Array<[string, string]>}>}
 * kind: "synthetic" | "edited" | "camera" | "info"
 */
export async function readMetadata(blob) {
  const findings = [];
  const facts = [];
  const add = (kind, title, detail) => findings.push({ kind, title, detail });

  const head = new Uint8Array(await blob.slice(0, 16).arrayBuffer());
  const magic = latin1.decode(head);
  let text = '';
  let tags = null;
  let exifBytes = null;

  if (magic.slice(4, 8) === 'ftyp' && !/heic|heif|mif1|avif/.test(magic.slice(8, 12))) {
    text = await mp4Text(blob);
    const encoder = /Lav[fc][\d.]+/.exec(text)?.[0];
    if (encoder) facts.push(['Encoder', `${encoder} (FFmpeg, used by editors and generators alike)`]);
  } else if (blob.size <= 64 * 1024 * 1024) {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    if (magic.startsWith('\x89PNG')) {
      for (const [key, value] of await pngText(bytes)) {
        text += `\n${key}: ${value}`;
        const settings = /Steps: \d+, (Sampler|CFG scale):/.test(value);
        if (key === 'parameters' || settings) {
          add('synthetic', 'Generation settings from a Stable Diffusion tool', printable(value));
        } else if ((key === 'prompt' || key === 'workflow') && /class_type|"nodes"/.test(value)) {
          if (!findings.some((f) => f.title.startsWith('ComfyUI'))) {
            add('synthetic', 'ComfyUI generation workflow', printable(value, 300));
          }
        } else if (key === 'invokeai_metadata' || key === 'sd-metadata') {
          add('synthetic', 'InvokeAI generation settings', printable(value));
        }
      }
    } else if (magic.startsWith('RIFF')) {
      const chunks = webpChunks(bytes);
      if (chunks.XMP) text += utf8.decode(chunks.XMP);
      if (chunks.EXIF) {
        text += latin1.decode(chunks.EXIF);
        exifBytes = chunks.EXIF; // exifr does not walk RIFF, but reads a bare TIFF block
      }
    }
    const xmpAt = latin1.decode(bytes.subarray(0, Math.min(bytes.length, 4 << 20))).match(/<x:xmpmeta[\s\S]*?<\/x:xmpmeta>/);
    if (xmpAt) text += xmpAt[0];
    try {
      tags = await exifr.parse(exifBytes ?? bytes, { iptc: true, xmp: true, userComment: true, mergeOutput: true });
    } catch {
      tags = null; // no metadata exifr understands
    }
  }

  if (tags) {
    const comment = tags.userComment ?? tags.UserComment;
    if (comment) {
      const value = typeof comment === 'string' ? comment : latin1.decode(Uint8Array.from(Object.values(comment)));
      const clean = value.replace(/\0/g, '');
      text += `\n${clean}`;
      if (/Steps: \d+/.test(clean)) add('synthetic', 'Generation settings from a Stable Diffusion tool', printable(clean.replace(/^(UNICODE|ASCII)/, '')));
    }
    for (const key of ['Software', 'CreatorTool', 'Credit', 'Artist', 'ImageDescription', 'Make', 'Model', 'DigitalSourceType']) {
      if (typeof tags[key] === 'string') text += `\n${key}: ${tags[key]}`;
    }
    if (tags.Make || tags.Model) {
      const camera = [tags.Make, tags.Model].filter(Boolean).join(' ');
      facts.push(['Camera', camera]);
      if (tags.ExposureTime && (tags.ISO || tags.FNumber) && !matchGenerator(camera)) {
        add('camera', `Camera settings from a ${camera}`,
          `Exposure ${tags.ExposureTime < 1 ? `1/${Math.round(1 / tags.ExposureTime)}` : tags.ExposureTime} s`
          + `${tags.FNumber ? `, f/${tags.FNumber}` : ''}${tags.ISO ? `, ISO ${tags.ISO}` : ''}. Anyone can copy these fields into another file.`);
      }
    }
    if (tags.Software) facts.push(['Software', String(tags.Software)]);
    const taken = tags.DateTimeOriginal ?? tags.CreateDate;
    if (taken) facts.push(['Taken', taken instanceof Date ? taken.toISOString().slice(0, 16).replace('T', ' ') : String(taken)]);
  }

  const sourceType = sourceTypeOf(text);
  if (sourceType) {
    const [kind, meaning] = SOURCE_TYPES[sourceType];
    add(kind, `The file is ${meaning}`, `IPTC digital source type "${sourceType}".`);
  }
  if (/TC260[^A-Za-z]{0,8}AIGC|["']?AIGC["']?\s*[:=>]\s*["']?\{/.test(text)) {
    add('synthetic', "Carries China's mandatory label for AI-generated content", 'Metadata field "AIGC", defined by standard GB 45438-2025.');
  }
  if (!findings.some((f) => f.kind === 'synthetic')) {
    // Only look where tools write their name: a prompt or caption may mention
    // anything. Tags and attributes count as separate lines, as compact XMP is one line.
    const named = text.split(/\n|<|\s(?=[\w:.-]+=["'])/).filter((l) => /software|creatortool|credit|artist|comment|encoder|source|title|©/i.test(l)).join('\n').slice(0, 1e6);
    const generator = matchGenerator(named);
    if (generator) add('synthetic', `Names ${generator} as its origin`, 'Found in the software or credit fields.');
  }
  return { findings, facts };
}
