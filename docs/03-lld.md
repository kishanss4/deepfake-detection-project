# Low-level design

## 1. Repository

```
ml/deepfake_detector/   Python package: data, training, evaluation, export
ml/assets/              face detector (YuNet, MIT)
ml/tests/               Python tests and fixture generators
web/src/lib/            browser engine, no UI code
web/src/ui/             React components
web/test/               Node tests, including Python/JavaScript parity
reports/                measured results, written by ml/ only
docs/                   this folder
data/ runs/ models/     local only, never committed
```

## 2. Contracts

### Evidence (every check returns this)

```js
{
  id: 'face',               // unique
  title: 'Face',            // shown in the ledger
  status: 'found' | 'clean' | 'skipped' | 'todo',
  direction: 'generated' | 'manipulated' | 'camera' | null,
  basis: 'signed' | 'embedded' | 'user' | 'claimed' | 'statistical',
  p: 0.97,                  // statistical checks only, calibrated
  finding: 'One sentence a non-expert understands.',
  limits: 'What this check cannot tell.',
  details: [['Signer', 'Google LLC'], ...]
}
```

### Verdict (`web/src/lib/verdict.js`)

`decide(evidence) -> { level, kind, headline, reason, decidedBy, p }`, a pure
function with no access to the file. Order of precedence: signed, embedded,
user-recorded, claimed, then the highest calibrated probability.
A camera signature counts only if it chains to the official C2PA trust list;
otherwise anyone could sign as a camera.

### Case file

JSON with `schema`, `file` (name, size, type, SHA-256), `verdict`, `evidence`,
`frames`, `stress`, `models` (name and SHA-256 of each network), `app` version
and `createdAt`. Same file and same versions give the same scores.

## 3. Pixels

### Resampling

One function, `resample(image, inverse, width, height)`, does every geometric
step in both languages. An output pixel averages k x k bilinear samples, with
`k = ceil(source pixels per output pixel - 0.25)`, at most 8. Library resizers
differ between OpenCV, PIL and Canvas; this does not.

### Faces (`faces.py`, `faces.js`)

1. Letterbox to 640 px, run YuNet, decode three strides, threshold 0.7, NMS 0.3.
2. Fit a similarity transform from five landmarks to a fixed template
   (eyes at y = 101, mouth corners at y = 175 of 256).
3. Warp to 256 x 256. The network sees the centre 224 x 224.

Faces with the eyes under 14 px apart are reported as too small, not guessed.

### Whole picture (`synthetic.py`, `synthetic.js`)

Short edge to 440 px, centre 384 x 384. Wide and tall pictures get extra views
along the long side.

## 4. Data

### Splits (`splits.py`)

- `test`: generators also seen in training, people never seen.
- `unseen`: generators never seen in training or validation.
- CelebV-HQ reals and the fakes they drive are joined by speaker and YouTube id
  with union-find, and a whole group goes to its strictest split.
- DeepFakeFace splits by the person id in the IMDB-WIKI file name, DeepGuard by
  connected swap pairs, AIGVDBench and DailyBench by the prompt or photo id that
  all generators share.
- `dedupe.py` compares 256-bit perceptual hashes of every training image with
  all held-out images and drops matches from training.

### Sampling (`dataset.py`)

origin -> label (exactly 50/50) -> generator (uniform) -> video -> frame.
Because the label is balanced within each origin, a network that only
recognises the origin scores exactly chance.

### Augmentation (`augment.py`)

`degrade` (geometry, colour, rescale, blur or sharpen, noise, JPEG or WebP) is
applied to both classes with the same parameters. `self_blend` makes 40 % of the
fakes from real crops: two copies of one face, one slightly altered, blended
through a random soft mask.

## 5. Models

| Expert | Network | Input | Trained on |
|---|---|---|---|
| Face | EfficientNetV2-B0, 5.9 M parameters | 224 px face | our GPU, from ImageNet weights |
| AI picture | ViT-S/16, 21.8 M parameters | 384 px view | published weights, adapted by us |
| Motion | small transformer over frame embeddings | 16 frames x 384 | our GPU |

Training runs in 32-bit. On GTX 16-series cards float16 autocast with
`channels_last` was measured at 20 images/s against 156 in plain 32-bit, and
EfficientNet-B0 returned NaN.

Calibration: Platt scaling on validation, every generator weighted equally.
Validation is used for model choice and calibration; `test` and `unseen` are
read once, by `evaluate.py`.

## 6. Browser runtime

- `worker.js` owns ONNX Runtime and the models; the page only passes pixels.
- Frames: seek an off-screen `<video>` to evenly spaced times, draw, read back.
- Models are cached with the Cache API under a versioned name.
- The C2PA SDK loads only if the bytes `c2pa` occur in the file.

## 7. Tests

| Test | Proves |
|---|---|
| `web/test/parity.test.mjs` | Same crop and same logit in Python and JavaScript |
| `web/test/verdict.test.mjs` | Precedence, bands, and that nothing found never reads as "real" |
| `web/test/watermark.test.mjs` | Decoding images marked by the original encoder; no false hits |
| `web/test/metadata.test.mjs` | Each label and tool trace; damaged files do not crash it |
| `ml/tests/` | Splits never share a person; sampling is balanced; alignment is exact |
| End to end (Playwright) | Drop a file, get a verdict, export the case file |
