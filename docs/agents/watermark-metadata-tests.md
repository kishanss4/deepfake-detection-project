# Watermark and metadata tests (work log)

## Status
- web/test/metadata.test.mjs: 91 tests, all pass (after the fixes below).
- web/test/watermark.test.mjs + fixtures: written, not yet run (fixtures need PyWavelets; installed to scratchpad pylib via `pip --target`, because the shared venv install was still running after 18 minutes).

## Bugs found and fixed in web/src/lib/metadata.js
1. PNG signature check never matched: `new TextDecoder('latin1')` is windows-1252 and turns byte 0x89 into another character, so every PNG text chunk (A1111, ComfyUI, XMP, AIGC) was silently ignored. Replaced by a real latin1 decoder object (top of file).
2. `sourceTypeOf` returned null for `<DigitalSourceType rdf:resource="...">` because the first regex match captured the word `rdf`. Now iterates all matches and returns the first known value.
3. WebP EXIF chunk was never parsed for camera data (exifr does not read RIFF). The bare chunk is now passed to exifr.
4. Compact one-line XMP with a caption mentioning Midjourney gave "Names Midjourney as its origin". Generator-name search now splits at tags and attributes as well as newlines.
5. Generation-settings heuristic matched "Steps: 3 ... Sampler of cheeses". Tightened to `Steps: N, (Sampler|CFG scale):`.

## False positives of findWatermark (6 tests per image, threshold 1e-8)
- 2500 synthetic unmarked images (hills, blobs, marble, gratings, checkers, noise, saturated, flat, gradients, greyscale, 40 percent JPEG-recompressed, random sizes 256-520): 0 found, smallest chance 8.7e-7 (smooth gradient, sd1 96/136).
- 500 JPEGs from data/raw/aiimage/*/fake (no real/ folders exist): 0 found, smallest chance 6.6e-3.
- 4000 pure gradients, sizes up to 2056x1156: smallest 2.1e-6, none below 1e-6.
- Reading: 1e-8 held in all 7000 images, margin about two orders of magnitude on structured images; votes are not independent coin flips, so the tail is heavier than the binomial. Most unmarked images vote all zeros (chroma centred), giving matched = number of zero bits in the payload.

## Still open
- Run watermark tests and measure detection after JPEG q90 and resizing (pending).
- JS decoder uses unrounded chroma; fixtures from the upstream encoder will confirm it.

## Rerun
- Fixtures: `PYTHONPATH=<scratchpad>/pylib .venv/Scripts/python.exe ml/tests/make_web_fixtures.py`
- Tests: `cd web && node --test test/`
