# Watermark and metadata tests

## Status
`node --test test/*.test.mjs` in web/: 111 tests, 0 failures (metadata 91, watermark 20). Nothing committed by this work; someone else's commit (a8c0d85 era) already contains the metadata.js fixes.

## What is tested
- web/test/watermark.test.mjs: payload constants, chanceOf maths, found/not-found on fixtures, alpha ignored, bottom crop, grid-shift crop, JPEG q90 copy (no crash, never another id), 8 unmarked hard cases (flat, stripes with block-sized period, saturated, greyscale, other payload, plain pictures), noise/white/black/grey, small/empty images, odd sizes.
- web/test/metadata.test.mjs: A1111 in tEXt/zTXt/iTXt (plain and compressed), ComfyUI, InvokeAI, name-only tools, IPTC source types (5 values x attribute/element/rdf:resource/bare x PNG/JPEG/WebP), TC260 AIGC, EXIF camera JPEG, WebP EXIF, MP4 udta and uuid, captions mentioning Gemini/Midjourney (EXIF, pretty XMP, compact XMP, PNG), empty/random/truncated (every prefix) files, 4 GB chunk lengths, bogus MP4 box sizes, bogus WebP lengths.
- Fixtures: web/test/fixtures (1.2 MB) from `ml/tests/make_web_fixtures.py`. The embedder is byte-identical to upstream `EmbedMaxDct.encode` (checked with the real maxDct.py on all three payloads; reference copy in the scratchpad `wm/` folder).

## Bugs found and fixed in web/src/lib/metadata.js
1. `new TextDecoder('latin1')` is windows-1252, so the PNG signature byte 0x89 never matched and all PNG text (A1111, ComfyUI, XMP, AIGC) was ignored. Now a real latin1 decoder (top of file).
2. `sourceTypeOf` failed on `<DigitalSourceType rdf:resource="...">` (captured the word `rdf`). Now takes the first known value among all matches.
3. WebP EXIF never reached exifr (it cannot walk RIFF): camera data was lost. The bare EXIF chunk is now parsed.
4. A compact one-line XMP with a caption mentioning Midjourney was reported as "Names Midjourney as its origin". Generator-name search now splits at tags and attributes too.
5. "Steps: 3 ... Sampler of cheeses" counted as Stable Diffusion settings. Regex now `Steps: N, (Sampler|CFG scale):`.
No bug found in watermark.js itself.

## Measured: false positives of findWatermark (threshold 1e-8, 6 tests per image)
- 2500 synthetic unmarked images (random kinds, sizes 256-520, 40 percent JPEG recompressed, some greyscale/saturated): 0 found; smallest chance 8.7e-7 (smooth gradient, sd1 96/136).
- 500 JPEGs from data/raw/aiimage/*/fake (AI images; real photos are checked separately, see the worklog): 0 found; smallest 6.6e-3.
- 4000 pure gradients up to 2056x1156: smallest 2.1e-6.
So 1e-8 held with about two orders of margin on structured images. Unmarked images mostly vote all zeros, so matched equals the payload's zero count (68/136, 28/46, 24/48 region), chance 0.1-0.5.

## Measured: detection of marked images (10 pictures each, 320x320, upstream encoder)
Lossless PNG: hills base 10/10 for all three payloads; sd1 marble 10/10; sd1 blobs 8/10; sdxl blobs 7/10; flux blobs 9/10; sdxl and flux on strongly veined marble 0/10 (upstream's own decoder gets only about 61 percent of bits there; JS agrees).
JPEG q90, JPEG q75, resize to 0.8: 0/120 detected for every payload (bit agreement about 0.6). The watermark survives lossless copies only, as the module says.
Bit agreement even when found is 0.84-0.99, never exact on every bit (upstream decode of the same sd1 file: 110/136, JS: 115/136), so tests require at least 75 percent.
Cutting the bottom rows keeps detection until too few blocks remain (sd1: 301 and 288 rows found, 272 and 256 not).

## Open / not verified
- `npm test` as written (`node --test test/`) fails on Node 22 ("Cannot find module test"). `node --test` (no argument) or `node --test test/*.test.mjs` works; package.json was not touched.
- No real photographs were available, so the false-positive figures use synthetic and AI JPEG images only.
- Real SDXL/FLUX/SD1 outputs were not available; fixtures come from the upstream encoder, not the real pipelines.
- png.mjs supports 8-bit grey/RGB/RGBA non-interlaced only. Compact-XMP attribute captions in the same tag as a keyword attribute are separated now, but exotic formatting is untested.
- Pywt was missing in the venv for a long time; a copy was installed with `pip --target` into the scratchpad `pylib` (the venv was not modified by me).

## Rerun
- Fixtures: `.venv/Scripts/python.exe ml/tests/make_web_fixtures.py` (needs PyWavelets, numpy, opencv)
- Tests: `cd web && node --test test/*.test.mjs`
- FP and detection scripts: scratchpad `fp/` and `det/` (gen.py, run.mjs), not committed.
