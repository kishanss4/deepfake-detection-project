import assert from 'node:assert/strict';
import test from 'node:test';
import { crc32, deflateSync } from 'node:zlib';
import { matchGenerator, pngText, readMetadata, sourceTypeOf } from '../src/lib/metadata.js';

// ---- byte builders ---------------------------------------------------------

const ascii = (s) => Buffer.from(s, 'latin1');
const be32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32BE(n); return b; };
const le32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };

const pngChunk = (type, body, length = body.length) =>
  Buffer.concat([be32(length), ascii(type), body, be32(crc32(Buffer.concat([ascii(type), body])))]);
const tEXt = (key, text) => pngChunk('tEXt', Buffer.concat([ascii(key), Buffer.from([0]), Buffer.from(text, 'latin1')]));
const zTXt = (key, text) => pngChunk('zTXt', Buffer.concat([ascii(key), Buffer.from([0, 0]), deflateSync(Buffer.from(text, 'latin1'))]));
const iTXt = (key, text, compressed = false, lang = 'en', translated = '') =>
  pngChunk('iTXt', Buffer.concat([
    ascii(key), Buffer.from([0, compressed ? 1 : 0, 0]), ascii(lang), Buffer.from([0]), Buffer.from(translated, 'utf8'), Buffer.from([0]),
    compressed ? deflateSync(Buffer.from(text, 'utf8')) : Buffer.from(text, 'utf8'),
  ]));
const IHDR = pngChunk('IHDR', Buffer.concat([be32(1), be32(1), Buffer.from([8, 0, 0, 0, 0])]));
const IEND = pngChunk('IEND', Buffer.alloc(0));
const png = (...chunks) => Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), IHDR, ...chunks, IEND]);

const jpegSegment = (marker, payload) => Buffer.concat([Buffer.from([0xff, marker]), Buffer.from([(payload.length + 2) >> 8, (payload.length + 2) & 255]), payload]);
const jpeg = (...segments) => Buffer.concat([Buffer.from([0xff, 0xd8]), ...segments, Buffer.from([0xff, 0xd9])]);
const jpegXmp = (xml) => jpegSegment(0xe1, Buffer.concat([ascii('http://ns.adobe.com/xap/1.0/\0'), Buffer.from(xml, 'utf8')]));

/** Little-endian TIFF directory; values larger than 4 bytes go after it. */
function ifd(entries, start) {
  const dirLength = 2 + entries.length * 12 + 4;
  const dir = Buffer.alloc(dirLength);
  dir.writeUInt16LE(entries.length, 0);
  const extra = [];
  let extraAt = start + dirLength;
  entries.forEach(({ tag, type, count, data }, i) => {
    const at = 2 + i * 12;
    dir.writeUInt16LE(tag, at);
    dir.writeUInt16LE(type, at + 2);
    dir.writeUInt32LE(count, at + 4);
    if (data.length <= 4) data.copy(dir, at + 8);
    else {
      dir.writeUInt32LE(extraAt, at + 8);
      const padded = data.length % 2 ? Buffer.concat([data, Buffer.from([0])]) : data;
      extra.push(padded);
      extraAt += padded.length;
    }
  });
  return Buffer.concat([dir, ...extra]);
}
const str = (tag, s) => ({ tag, type: 2, count: s.length + 1, data: Buffer.from(`${s}\0`, 'latin1') });
const short = (tag, n) => { const data = Buffer.alloc(2); data.writeUInt16LE(n); return { tag, type: 3, count: 1, data }; };
const rational = (tag, a, b) => ({ tag, type: 5, count: 1, data: Buffer.concat([le32(a), le32(b)]) });

function exifJpeg({ make, model, exposure, iso, fnumber, description }) {
  const exifEntries = [exposure && rational(0x829a, ...exposure), fnumber && rational(0x829d, ...fnumber), iso && short(0x8827, iso)].filter(Boolean);
  const entries = (pointer) => [
    description && str(0x010e, description),
    make && str(0x010f, make),
    model && str(0x0110, model),
    exifEntries.length && { tag: 0x8769, type: 4, count: 1, data: le32(pointer) },
  ].filter(Boolean);
  const ifd0Length = ifd(entries(0), 8).length;
  const tiff = Buffer.concat([ascii('II'), Buffer.from([42, 0]), le32(8), ifd(entries(8 + ifd0Length), 8), exifEntries.length ? ifd(exifEntries, 8 + ifd0Length) : Buffer.alloc(0)]);
  return jpeg(jpegSegment(0xe1, Buffer.concat([ascii('Exif\0\0'), tiff])));
}

const riff = (...chunks) => {
  const body = Buffer.concat([ascii('WEBP'), ...chunks]);
  return Buffer.concat([ascii('RIFF'), le32(body.length), body]);
};
const riffChunk = (type, body, length = body.length) => Buffer.concat([ascii(type), le32(length), body, body.length % 2 ? Buffer.from([0]) : Buffer.alloc(0)]);

const box = (type, ...parts) => {
  const body = Buffer.concat(parts);
  return Buffer.concat([be32(body.length + 8), ascii(type), body]);
};
const FTYP = box('ftyp', ascii('isom'), be32(512), ascii('isomiso2mp41'));
const mp4 = (...boxes) => Buffer.concat([FTYP, ...boxes]);

const read = (bytes) => readMetadata(new Blob([bytes]));
const titles = (r) => r.findings.map((f) => f.title);
const synthetic = (r) => r.findings.filter((f) => f.kind === 'synthetic');

const XMP = (inner) => `<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n<x:xmpmeta xmlns:x="adobe:ns:meta/">\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n${inner}\n</rdf:RDF>\n</x:xmpmeta>\n<?xpacket end="w"?>`;
const IPTC = 'http://cv.iptc.org/newscodes/digitalsourcetype/';
const xmpVariants = (value) => ({
  attribute: XMP(`<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" Iptc4xmpExt:DigitalSourceType="${IPTC}${value}"/>`),
  element: XMP(`<rdf:Description rdf:about="">\n<Iptc4xmpExt:DigitalSourceType>${IPTC}${value}</Iptc4xmpExt:DigitalSourceType>\n</rdf:Description>`),
  resource: XMP(`<rdf:Description rdf:about="">\n<Iptc4xmpExt:DigitalSourceType rdf:resource="${IPTC}${value}"/>\n</rdf:Description>`),
  bare: XMP(`<rdf:Description rdf:about="" Iptc4xmpExt:DigitalSourceType="${value}"/>`),
});

const containers = {
  png: (xml) => png(iTXt('XML:com.adobe.xmp', xml)),
  jpeg: (xml) => jpeg(jpegXmp(xml)),
  webp: (xml) => riff(riffChunk('VP8L', Buffer.from([0x2f, 0, 0, 0, 0, 0])), riffChunk('XMP ', Buffer.from(xml, 'utf8'))),
};

const A1111 = 'a red fox in the snow, masterpiece\nNegative prompt: blurry, lowres\nSteps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1234, Size: 512x768, Model hash: 1a2b3c4d5e';
const SETTINGS_TITLE = 'Generation settings from a Stable Diffusion tool';

// ---- generator settings in PNG ---------------------------------------------

test('A1111 parameters in tEXt, zTXt and both iTXt flavours', async () => {
  for (const chunk of [tEXt('parameters', A1111), zTXt('parameters', A1111), iTXt('parameters', A1111), iTXt('parameters', A1111, true, 'de', 'Parameter')]) {
    const r = await read(png(chunk));
    assert.deepEqual(titles(r), [SETTINGS_TITLE]);
    assert.equal(r.findings[0].kind, 'synthetic');
    assert.match(r.findings[0].detail, /Steps: 28/);
  }
});

test('settings are recognised under another key and with non-ASCII prompts', async () => {
  const r1 = await read(png(tEXt('Comment', A1111)));
  assert.deepEqual(titles(r1), [SETTINGS_TITLE]);
  const prompt = '夕焼けの猫 🐈\nSteps: 20, Sampler: Euler a, CFG scale: 5';
  const r2 = await read(png(iTXt('parameters', prompt, true)));
  assert.match(r2.findings[0].detail, /夕焼けの猫/);
});

test('InvokeAI metadata keys', async () => {
  for (const key of ['invokeai_metadata', 'sd-metadata']) {
    const r = await read(png(tEXt(key, '{"model":"sdxl"}')));
    assert.deepEqual(titles(r), ['InvokeAI generation settings']);
  }
});

test('ComfyUI workflow and prompt are reported once', async () => {
  const workflow = '{"nodes":[{"id":1,"type":"KSampler"}],"links":[]}';
  const prompt = '{"3":{"class_type":"KSampler","inputs":{"seed":1}}}';
  for (const chunks of [[tEXt('workflow', workflow)], [tEXt('prompt', prompt)], [tEXt('prompt', prompt), tEXt('workflow', workflow)]]) {
    const r = await read(png(...chunks));
    assert.equal(r.findings.length, 1);
    assert.match(r.findings[0].title, /^ComfyUI/);
  }
});

test('a prompt or workflow key without ComfyUI content proves nothing', async () => {
  const r = await read(png(tEXt('prompt', 'a photo of a cat'), tEXt('workflow', '{"foo":1}')));
  assert.deepEqual(r.findings, []);
});

test('a damaged zTXt chunk does not stop the others from being read', async () => {
  const bad = pngChunk('zTXt', Buffer.concat([ascii('parameters'), Buffer.from([0, 0]), Buffer.from('not deflate at all')]));
  const r = await read(png(bad, tEXt('Software', 'NovelAI')));
  assert.ok(r.findings.length >= 1);
  const pairs = await pngText(new Uint8Array(png(bad, tEXt('Software', 'NovelAI'))));
  assert.deepEqual(pairs.map((p) => p[0]), ['parameters', 'Software']);
});

test('tools that only name themselves', async () => {
  for (const [key, value, name] of [['Software', 'NovelAI', 'NovelAI'], ['Comment', 'Made with Midjourney v6', 'Midjourney'], ['Credit', 'Made with Google AI', 'Google AI'], ['Software', 'Adobe Firefly 3', 'Adobe Firefly']]) {
    const r = await read(png(tEXt(key, value)));
    assert.equal(r.findings.length, 1, `${key}: ${value}`);
    assert.equal(r.findings[0].title, `Names ${name} as its origin`);
  }
});

test('matchGenerator spot checks', () => {
  assert.equal(matchGenerator('Stable Diffusion XL'), 'Stable Diffusion');
  assert.equal(matchGenerator('DALL·E 3'), 'OpenAI');
  assert.equal(matchGenerator('FLUX.1 [dev]'), 'FLUX');
  assert.equal(matchGenerator('Adobe Photoshop 25.0'), null);
  assert.equal(matchGenerator('Canon EOS R5'), null);
  assert.equal(matchGenerator(''), null);
});

// ---- IPTC digital source type ----------------------------------------------

for (const [value, kind, words] of [
  ['trainedAlgorithmicMedia', 'synthetic', /generative AI/],
  ['compositeWithTrainedAlgorithmicMedia', 'edited', /edited with generative AI/],
  ['digitalCapture', 'camera', /digital camera/],
  ['computationalCapture', 'camera', /computational camera/],
  ['algorithmicMedia', 'synthetic', /algorithm/],
]) {
  for (const [shape, xml] of Object.entries(xmpVariants(value))) {
    for (const [container, build] of Object.entries(containers)) {
      test(`DigitalSourceType ${value}, ${shape}, in ${container}`, async () => {
        const r = await read(build(xml));
        const hits = r.findings.filter((f) => f.detail.includes(`"${value}"`));
        assert.equal(hits.length, 1, JSON.stringify(r.findings));
        assert.equal(hits[0].kind, kind);
        assert.match(hits[0].title, words);
      });
    }
  }
}

test('sourceTypeOf ignores unknown values and prefix lookalikes', () => {
  assert.equal(sourceTypeOf(`DigitalSourceType="${IPTC}digitalCreation"`), null);
  assert.equal(sourceTypeOf(`DigitalSourceType="${IPTC}trainedAlgorithmicData"`), null);
  assert.equal(sourceTypeOf('nothing here'), null);
  assert.equal(sourceTypeOf(''), null);
  assert.equal(sourceTypeOf(`DigitalSourceType="${IPTC}"`), null);
});

test('the label is found when the file mentions DigitalSourceType twice', () => {
  const text = `<x:xmpmeta DigitalSourceType rdf:resource="${IPTC}trainedAlgorithmicMedia"/>`;
  assert.equal(sourceTypeOf(text), 'trainedAlgorithmicMedia');
});

// ---- China's AIGC label ----------------------------------------------------

const AIGC_JSON = '{"Label":"1","ContentProducer":"001191110108MA01KP2T5U00000","ProduceID":"abc123","ReservedCode1":"","ContentPropagator":"","PropagateID":"","ReservedCode2":""}';
const AIGC_TITLE = /mandatory label/;

test('TC260 AIGC label as an XMP element, an XMP attribute and a PNG key', async () => {
  const element = XMP(`<rdf:Description rdf:about="" xmlns:TC260="http://www.tc260.org.cn/ns/AIGC/1.0/">\n<TC260:AIGC>${AIGC_JSON}</TC260:AIGC>\n</rdf:Description>`);
  const attribute = XMP(`<rdf:Description rdf:about="" TC260:AIGC='${AIGC_JSON}'/>`);
  for (const bytes of [jpeg(jpegXmp(element)), jpeg(jpegXmp(attribute)), png(iTXt('XML:com.adobe.xmp', element)), png(tEXt('AIGC', AIGC_JSON)), png(iTXt('AIGC', `"AIGC":${AIGC_JSON}`))]) {
    const r = await read(bytes);
    assert.ok(r.findings.some((f) => f.kind === 'synthetic' && AIGC_TITLE.test(f.title)), JSON.stringify(r.findings));
  }
});

test('TC260 AIGC label in an MP4 and a WebP', async () => {
  const user = box('udta', box('AIGC', ascii(`"AIGC":${AIGC_JSON}`)));
  const r1 = await read(mp4(box('moov', user), box('mdat', Buffer.alloc(64))));
  assert.ok(r1.findings.some((f) => AIGC_TITLE.test(f.title)));
  const r2 = await read(riff(riffChunk('XMP ', Buffer.from(XMP(`<TC260:AIGC>${AIGC_JSON}</TC260:AIGC>`)))));
  assert.ok(r2.findings.some((f) => AIGC_TITLE.test(f.title)));
});

test('the word AIGC in ordinary prose is not a label', async () => {
  const r = await read(png(tEXt('Description', 'Slides from the AIGC conference in Hangzhou, TC260 working group dinner')));
  assert.deepEqual(r.findings, []);
});

// ---- camera data -----------------------------------------------------------

test('JPEG with EXIF Make, Model, ExposureTime and ISO', async () => {
  const r = await read(exifJpeg({ make: 'Canon', model: 'EOS R5', exposure: [1, 250], iso: 400, fnumber: [28, 10] }));
  assert.deepEqual(r.facts.find(([k]) => k === 'Camera'), ['Camera', 'Canon EOS R5']);
  const cam = r.findings.filter((f) => f.kind === 'camera');
  assert.equal(cam.length, 1);
  assert.equal(cam[0].title, 'Camera settings from a Canon EOS R5');
  assert.match(cam[0].detail, /1\/250 s, f\/2\.8, ISO 400/);
  assert.equal(synthetic(r).length, 0);
});

test('a long exposure is printed in seconds, a camera without exposure data is only a fact', async () => {
  const r = await read(exifJpeg({ make: 'Nikon', model: 'Z6', exposure: [2, 1], iso: 100 }));
  assert.match(r.findings[0].detail, /Exposure 2 s, ISO 100/);
  const r2 = await read(exifJpeg({ make: 'Nikon', model: 'Z6' }));
  assert.deepEqual(r2.findings, []);
  assert.deepEqual(r2.facts[0], ['Camera', 'Nikon Z6']);
});

test('EXIF without camera data gives no camera finding', async () => {
  const r = await read(exifJpeg({ description: 'holiday' }));
  assert.deepEqual(r.findings, []);
});

// ---- other containers ------------------------------------------------------

test('WebP with an EXIF chunk', async () => {
  const exif = exifJpeg({ make: 'Sony', model: 'A7 IV', exposure: [1, 60], iso: 800 });
  const tiff = exif.subarray(4 + 2 + 6, exif.length - 2); // strip SOI, APP1 header, EOI
  const r = await read(riff(riffChunk('VP8L', Buffer.from([0x2f, 0, 0, 0, 0, 0])), riffChunk('EXIF', tiff)));
  assert.ok(r.findings.some((f) => f.kind === 'camera' && /Sony A7 IV/.test(f.title)), JSON.stringify(r));
});

test('MP4 with a udta string, found whether moov comes before or after mdat', async () => {
  const user = box('udta', box('©cmt', Buffer.from([0, 0, 0, 0]), ascii('Created with Kling AI')), box('©too', ascii('Lavf60.16.100')));
  const mdat = box('mdat', Buffer.alloc(1000, 7));
  for (const file of [mp4(box('moov', user), mdat), mp4(mdat, box('moov', user)), mp4(box('free', Buffer.alloc(8)), box('moov', user), box('mdat', Buffer.alloc(0)))]) {
    const r = await read(file);
    assert.deepEqual(titles(r), ['Names Kling as its origin']);
    assert.deepEqual(r.facts, [['Encoder', 'Lavf60.16.100 (FFmpeg, used by editors and generators alike)']]);
  }
});

test('MP4: a generator name inside the media data is not metadata', async () => {
  const r = await read(mp4(box('moov', box('udta', box('©too', ascii('Lavf58.76.100')))), box('mdat', ascii('comment: Midjourney Sora Kling Veo'.repeat(50)))));
  assert.deepEqual(r.findings, []);
});

test('MP4 XMP uuid box with the source type', async () => {
  const r = await read(mp4(box('uuid', Buffer.alloc(16), Buffer.from(xmpVariants('trainedAlgorithmicMedia').resource)), box('mdat', Buffer.alloc(8))));
  assert.ok(r.findings.some((f) => f.kind === 'synthetic' && /generative AI/.test(f.title)), JSON.stringify(r.findings));
});

// ---- things that look like AI but are not ----------------------------------

const CAPTION = 'Taken on the roof of the observatory after dinner. Dad says the bright cluster is the Gemini constellation, and my cousin, who works at a design studio, keeps comparing the sky to a Midjourney painting and an imagen of Sora the dog. Nothing here was generated by anything but a Canon.';

test('a photo whose caption merely mentions generators', async () => {
  const exif = await read(exifJpeg({ make: 'Canon', model: 'EOS R5', exposure: [1, 125], iso: 800, description: CAPTION }));
  assert.equal(synthetic(exif).length, 0, JSON.stringify(exif.findings));
  const pretty = await read(jpeg(jpegXmp(XMP(`<rdf:Description rdf:about="">\n<dc:description>\n<rdf:Alt><rdf:li xml:lang="x-default">${CAPTION}</rdf:li></rdf:Alt>\n</dc:description>\n</rdf:Description>`))));
  assert.deepEqual(pretty.findings, []);
  const text = await read(png(tEXt('Description', CAPTION), iTXt('Comment', 'ok')));
  assert.deepEqual(text.findings, []);
});

test('the same caption in a compact, single-line XMP packet', async () => {
  const compact = `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="Adobe Lightroom Classic 13.0"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">Observatory night</rdf:li></rdf:Alt></dc:title><dc:description><rdf:Alt><rdf:li xml:lang="x-default">${CAPTION}</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>`;
  for (const bytes of [jpeg(jpegXmp(compact)), png(iTXt('XML:com.adobe.xmp', compact)), riff(riffChunk('XMP ', Buffer.from(compact)))]) {
    const r = await read(bytes);
    assert.equal(synthetic(r).length, 0, JSON.stringify(r.findings));
  }
});

test('a description key with settings-like words is not a generator trace', async () => {
  const r = await read(png(tEXt('Description', 'Steps: 3 to the summit. Sampler of local cheeses.')));
  assert.deepEqual(r.findings, []);
});

// ---- hostile and broken input ----------------------------------------------

test('empty file, one byte, magic only', async () => {
  for (const bytes of [Buffer.alloc(0), Buffer.from([0x89]), Buffer.from([0x89, 0x50, 0x4e, 0x47]), ascii('RIFF'), ascii('\0\0\0\x18ftyp'), Buffer.from([0xff, 0xd8])]) {
    const r = await read(bytes);
    assert.deepEqual(r.findings, []);
  }
});

test('random bytes, with and without a format signature', async () => {
  let seed = 99;
  const random = (n) => Buffer.from(Array.from({ length: n }, () => (seed = (seed * 1664525 + 1013904223) >>> 0) >>> 24));
  const heads = [Buffer.alloc(0), Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), ascii('RIFF\x10\0\0\0WEBP'), Buffer.concat([be32(24), ascii('ftypisom')]), Buffer.from([0xff, 0xd8, 0xff, 0xe1])];
  for (const head of heads) {
    for (const n of [0, 1, 15, 16, 17, 64, 1000, 20000]) {
      const r = await read(Buffer.concat([head, random(n)]));
      assert.ok(Array.isArray(r.findings) && Array.isArray(r.facts));
    }
  }
});

test('a PNG chunk that claims 4 GB, before and after a real text chunk', async () => {
  const huge = pngChunk('tEXt', ascii('x'), 0xffffffff);
  const before = await read(png(huge, tEXt('parameters', A1111)));
  assert.ok(Array.isArray(before.findings));
  const after = await read(png(tEXt('parameters', A1111), huge));
  assert.deepEqual(titles(after), [SETTINGS_TITLE]);
  const zero = await read(png(pngChunk('tEXt', Buffer.alloc(0)), pngChunk('iTXt', Buffer.alloc(0)), pngChunk('zTXt', Buffer.alloc(0)), tEXt('parameters', A1111)));
  assert.deepEqual(titles(zero), [SETTINGS_TITLE]);
});

test('text chunks without terminators or with lone keywords', async () => {
  const chunks = ['tEXt', 'zTXt', 'iTXt'].flatMap((type) => [pngChunk(type, ascii('parameters')), pngChunk(type, Buffer.from([0])), pngChunk(type, Buffer.from([0, 1, 0, 0]))]);
  const r = await read(png(...chunks));
  assert.ok(Array.isArray(r.findings));
});

test('MP4 boxes with impossible sizes end the scan instead of looping', async () => {
  const sizes = [be32(0), be32(1), be32(5), be32(7), be32(0xffffffff)];
  for (const size of sizes) {
    const bad = Buffer.concat([size, ascii('moov'), Buffer.alloc(24, 0x41)]);
    const r = await read(Buffer.concat([FTYP, bad]));
    assert.ok(Array.isArray(r.findings));
  }
  const extended = Buffer.concat([be32(1), ascii('moov'), Buffer.from([0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]), Buffer.alloc(16)]);
  assert.ok(Array.isArray((await read(Buffer.concat([FTYP, extended]))).findings));
  const zeroExtended = Buffer.concat([be32(1), ascii('free'), Buffer.alloc(8), Buffer.alloc(16)]);
  assert.ok(Array.isArray((await read(Buffer.concat([FTYP, zeroExtended]))).findings));
});

test('WebP chunks with impossible lengths', async () => {
  const r = await read(riff(riffChunk('VP8L', Buffer.alloc(4)), riffChunk('XMP ', ascii('x'), 0xffffffff)));
  assert.ok(Array.isArray(r.findings));
  const zero = await read(riff(riffChunk('XMP ', Buffer.alloc(0))));
  assert.deepEqual(zero.findings, []);
});

test('every prefix of a rich file can be read', async () => {
  const files = [
    png(tEXt('parameters', A1111), zTXt('workflow', '{"nodes":[]}'), iTXt('XML:com.adobe.xmp', xmpVariants('trainedAlgorithmicMedia').resource, true)),
    exifJpeg({ make: 'Canon', model: 'EOS R5', exposure: [1, 250], iso: 400 }),
    jpeg(jpegXmp(xmpVariants('digitalCapture').element)),
    riff(riffChunk('XMP ', Buffer.from(xmpVariants('digitalCapture').attribute))),
    mp4(box('moov', box('udta', box('©cmt', ascii('Veo')))), box('mdat', Buffer.alloc(40))),
  ];
  for (const file of files) {
    for (let n = 0; n <= file.length; n++) {
      const r = await read(file.subarray(0, n));
      assert.ok(Array.isArray(r.findings));
    }
  }
});

test('findings and facts have the documented shape', async () => {
  const r = await read(png(tEXt('parameters', A1111), iTXt('XML:com.adobe.xmp', xmpVariants('trainedAlgorithmicMedia').element)));
  for (const f of r.findings) {
    assert.ok(['synthetic', 'edited', 'camera', 'info'].includes(f.kind));
    assert.equal(typeof f.title, 'string');
    assert.equal(typeof f.detail, 'string');
  }
  for (const [k, v] of r.facts) assert.ok(typeof k === 'string' && typeof v === 'string');
});
