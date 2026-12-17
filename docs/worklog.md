# Worklog

Commits and pull requests carry only the repository owner's name. No co-author or tool lines.

The live state of the rebuild, kept so that work can resume after any interruption.
The plan is in [04-roadmap.md](04-roadmap.md). Findings of helper agents are in [agents/](agents/).

## Resume here

Commands run from `ml/` with `../.venv/Scripts/python.exe -m deepfake_detector.<module>`. Start long ones with
`powershell -File ml/run_detached.ps1 <log> deepfake_detector.<module> ...`, so that they survive the end of a session.

**17 December, where the voice work stands** (plan: [05-voice-data.md](05-voice-data.md); rule: our own models, rich open data,
our own fakes, others' finished detectors only as inspiration):

- `voice_sources.py`: YODAS2, VoxLingua107, ASVspoof 5 and WaveFake, read over HTTP ranges; broken streams resume. All four
  work against the real servers in miniature (WaveFake: real LJSpeech plus seven vocoders, waveglow and hifiGAN only in
  validation; 20 minutes, most of it the 2.6 GB LJSpeech archive).
- `voice_factory.py`: our own fakes as Vocos, EnCodec, DAC and SNAC copies of genuine YODAS2 and VoxLingua clips; Mimi copies
  of validation clips only, as a maker never trained on. Same length as the original.
- In miniature on the CPU: data, factory, probe and one training epoch run end to end (`scratchpad/py/mini_train.py` idea:
  copy a small `data/voice`, half the groups to validation). Run miniatures with `CUDA_VISIBLE_DEVICES=-1`: on the GTX 1650
  the probe's float16 gave NaN everywhere; `averages` now stops on non-finite features.
- Next: `voice2` from `base` on Kaggle (notebook `ml/cloud/voice.ipynb`: data, factory, probe, voice2, evaluation), then
  voice-cloning TTS in the factory.
- **Voice UI, unfinished (17 Dec, evening).** Written: `web/src/lib/voice.js` (windows as in voice.py, speech finding,
  spectrogram, decoding; `web/test/voice.test.mjs`), worker task `voice`, models load by name (the voice model only when there
  is speech), voice evidence and its own headlines, `web/src/ui/Soundprint.jsx` (spectrogram under the UV lamp, a bar per
  judged stretch, player), audio on Examine and Batch, Accuracy rows for voice, `export_onnx.py --voice`. Unit tests (142)
  and build pass. **Not yet done:** look at it in the browser (`npm run dev`, drop a WAV), e2e test with a public-domain
  LJSpeech clip, the damage table on Accuracy still says "Trained on / Never seen" for voice, then a Web Interface
  Guidelines review. Development model: `web/public/models/voice-dev.onnx` (untrained head, 61.6 MB, untracked).
- Web: Vercel's agent skills are installed (`skills-lock.json`); the first Web Interface Guidelines review is fixed in d905e9d.

**Paused on 12 December: the laptop overheats. Do not restart training on it before its cooling is fixed.** After a full power
reset the speed was normal again. In a second run (23:25) the GPU went from 73 C to 88.5 C within about three minutes of work at
under 50 W; then the firmware cut it to 300 MHz and 10 W, and the whole laptop lagged. In the first run the same slowdown lasted
until the laptop was switched off. Either clean or repair the fans, or train on a cloud GPU. `runs/pic1/best.pt` holds the
starting weights only: no epoch has finished.

**Training now goes to Kaggle.** Everything is ready: `data/kaggle/dataset` (13.2 GB, private data set) and
`ml/cloud/underlight.ipynb`; steps in [ml/cloud/README.md](../ml/cloud/README.md). A miniature run of all five steps, the rebuilt
data (identical to the original) and stopping and continuing were tested on 13 December, on the CPU only. Not tested: Kaggle itself.
Microsoft Defender blocks `kaggle.exe` on this PC by rule, so upload in the browser; do not work around it.

Private notebooks, all with GPU T4 x2 and internet on. They run on Kaggle's servers, with no
browser open. Each stops by itself after 11 hours; the weekly allowance is 30 hours.

| Notebook | Trains | State when last seen |
| --- | --- | --- |
| [notebook26b3f8d129](https://www.kaggle.com/code/kishanss1804/notebook26b3f8d129), version 4 | `pic1`, `embed`, `motion1`, `dedupe`, `face1` | **finished** in 2 h 25 min; downloaded into `runs/`, `data/clips/embeddings.*`, `data/faces/excluded.txt` |
| [notebook8fd755b79d](https://www.kaggle.com/code/kishanss1804/notebook8fd755b79d), version 1 | voice: `voice_data`, `voice_probe`, `voice1`, `voice_eval` | **finished** (2 h 30 min, after hours in the queue); downloaded into `runs/voice*` and `reports/voice_start_tuned/` |
| [notebook54888af1ff](https://www.kaggle.com/code/kishanss1804/notebook54888af1ff), version 1 | voice2: `voice_data`, `voice_factory`, `voice_probe`, `voice2`, `voice_eval` | **started** 17 December, running at once (no queue); 4 h 56 min of the week's 30 used before it |

Versions 1 to 3 of the first one failed because Kaggle lacks onnxruntime. **"Successfully ran" only means that the notebook ended**: read
the last lines of its log, which say "ready" or "NOT READY" for each model. The plain `/log` page shows the last finished version; a
running one is under "View Active Events". When a run is finished, download its Output and put the `runs` folder (and `reports` of the
voice run) into the repository root, then go to step 1.

Alternative, only with working cooling: run `powershell -File ml/pipeline.ps1`. It does the rest by itself: `pic1` (from the beginning, no epoch was finished),
`embed`, `motion1`, a quick check of `extract`, `dedupe`, `face1`. Follow `runs/pipeline.log` in the repository root.
"all steps done" means go to step 1; "failed" names the log to read.

1. `evaluate_synthetic pictures --run pic1`, once, when the choice is final.
2. `evaluate_synthetic motion --run motion1`. Ship it only if it beats single frames.
3. `evaluate runs/face1/best.pt`.
4. If a number is weak, run experiments on validation data before touching the test data again.
5. `export_onnx --synthetic pic1 --face face1 --motion motion1`, then rebuild and run `npm test` and `npm run e2e` in `web/`.
6. GPT Image 2 pattern ([01-research.md](01-research.md), section 5): position search, fresh ChatGPT pictures, then a reader in the app.
7. README, requirements file, model card, roadmap status.
8. Voice in the web app (M7): `web/src/lib/voice.js` (decode, 16 kHz, speech finder, windows like `voice.py`), a worker task, audio files
   on the examine page, an evidence row, verdict rules, the accuracy page, tests. The model must be below 100 MB in one file
   (limit of GitHub) and loads only when there is speech. `to_onnx(bits=4)` in `export_onnx.py` (needs the package
   `onnx_ir`) gave 75.8 MB instead of 203.6 MB for 7 layers, and under 0.9 s per window on this laptop outside the browser. Its effect
   on real verdicts is unknown until `voice1` is trained: the test used an untrained head.

`web/public/models/` currently holds an untrained placeholder for the face model. Do not commit it.

## Jobs (12 December 2026, 21:15)

| Job | Log | State |
| --- | --- | --- |
| All downloads | `data_download*.log` | complete |
| Cut video clips | `clips.log` | complete |
| Extract faces | `extract.log` | complete |
| Train picture expert `pic1` | `runs/pic1.log` | paused before the first epoch ended, see above |

Since 20:33 `ml/pipeline.ps1` runs every remaining training step by itself (`runs/pipeline.log`, `runs/<step>.log`).
After a restart of the computer, start it again; finished steps are skipped. Live preview: `npm run dev --prefix web -- --port 5180`.

## Agents

| Agent | Task | Result | State |
| --- | --- | --- | --- |
| Watermark and metadata tests | Tests, fixtures, false-positive rates | [agents/watermark-metadata-tests.md](agents/watermark-metadata-tests.md) | done, committed, rerun by hand: 111 of 111 pass |

No agent is running. The review of reverse-SynthID in [agents/reverse-synthid-review.md](agents/reverse-synthid-review.md) was done by hand.

## Done

- Interface: start page, examination, live call, batch, accuracy; daylight and UV themes; phone layout. Looked at in Edge.
- 133 web tests and 7 browser tests pass: metadata, watermarks, pixel parity with Python, verdict rules.
- Watermark reader on 300 real photos: no false alarm.
- A Sora video and FLUX and Z-Image pictures are recognised in the real browser app with the published starting weights.

## Measured so far

First Kaggle training, AUC on **validation** data (used to choose the weights, so not a result to quote; test data is still unread):

| Expert | Before | After | Reading |
| --- | --- | --- | --- |
| `face1` | 0.889 (epoch 1) | 0.964 (epoch 9 of 15) | good on all nine fakes (0.941 to 0.979); later epochs overfit |
| `pic1` | 0.898 | 0.925 | pictures 0.920, video frames 0.918. Weak: edits by Qwen 0.83, image-to-video 0.45 to 0.80. Map 0.50 to 0.75 |
| `motion1` | 0.924 (frames alone) | 0.927 | no real gain: best of 54 checks, and it learns the training clips by heart. Do not ship |

Voice `voice1` (start "tuned", 5 layers). Validation 0.992. Test numbers were read once:

| | AUC | Fakes caught | Genuine passed |
| --- | --- | --- | --- |
| In-the-Wild, new speakers | 0.999 | 99.7 % | 91.8 % |
| 14 commercial services of 2026 | 0.996 | 99.9 % | 78.8 % |

**Neither may be quoted as unseen.** The card of the starting model (`wasitaigeneratedcom/ai-voice-detector-small`) names no
training data, and the same publisher made the commercial set and reports In-the-Wild as a benchmark. Second problem, false
alarms: genuine English passes only 56 %, Portuguese 27 %, Japanese 52 %, while the ranking within each language is 0.97 to 1.00.
So the scores shift with the recording source; one threshold does not fit. Echo is the worst damage (genuine passed: 71 % on
In-the-Wild, 35 % on commercial). Do not ship `voice1`.

Plan for `voice2`, chosen on validation only: start from `base` (XLS-R, never trained on fakes, so the tests stay clean); real
speech from more sources and languages, but **not** VoxPopuli, LibriTTS, MLS or FLEURS, which hold the commercial set's genuine
clips; fakes in the same languages, so that language cannot give the answer (full MLAAD has 50+ languages, but it is gated on
Hugging Face and must be accepted by the owner, CC BY-NC); echo in training far more often; the threshold set for few false alarms
on a pool of genuine speech of every source.

`pic1` is limited by its data: only 888 real and 913 generated training pictures. So get more recent pictures (generators and real
photos) before tuning anything else, and read the test data only after that.

Preliminary, small samples (27 to 52 real pictures per generator), not to be quoted as results:

| AI-picture expert on | flux | flux2 | gpt_image2 | nano_banana2 | qwen_image | sd35 |
| --- | --- | --- | --- | --- | --- | --- |
| AUC | 0.974 | 0.891 | 0.906 | 0.956 | 0.968 | 0.922 |

At the model's default threshold only 68 to 90 % of real pictures pass, so it needs calibration.

Shrinking the picture model: 8-bit weights changed 2 of 40 verdicts for 25 % less time; half-precision storage halves the
download with a largest logit difference of 0.013. The second one is used.

## Learned the hard way

- Until 13 December `train.py` crashed at once with pandas 3 (`groupby.indices` gives arrays). Run every step in miniature before a
  long job; `ml/tests/test_faces_loader.py` covers this one.
- On the GTX 1650, train in plain fp32 with the default memory layout (156 images/s). Half precision with channels_last is
  eight times slower, and EfficientNet-B0 gives NaN in half precision.
- 16 GB of memory carry about 6 worker processes. With 9, Windows killed one and the whole pool died.
- The published data sets give the answer away: in DailyBench real photos are 512 px and fakes up to 1056 px; in AIGVDBench
  real clips are 1080p at 30 fps and fakes mostly 8 to 24 fps. `pictures.py` and `clips.py` equalise both classes first.
- The same prompt appears under several generators. Fakes of held-out generators are dropped if their prompt was trained on.
- ONNX Runtime Web starts its threads from the script it lives in. Bundled, that is our own worker, and loading hangs
  without an error. Its loader must stay a separate file (`web/src/lib/worker.js`).
- The FLUX watermark is 46 bits long, not 48: leading zeros are dropped upstream.
