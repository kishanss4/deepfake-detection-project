# Worklog

Commits and pull requests carry only the repository owner's name. No co-author or tool lines.

The live state of the rebuild, kept so that work can resume after any interruption.
The plan is in [04-roadmap.md](04-roadmap.md). Findings of helper agents are in [agents/](agents/).

## Resume here

Commands run from `ml/` with `../.venv/Scripts/python.exe -m deepfake_detector.<module>`. Start long ones with
`powershell -File ml/run_detached.ps1 <log> deepfake_detector.<module> ...`, so that they survive the end of a session.

1. Wait for `clips` (`clips.log`), then `tune_synthetic --name pic1` (GPU).
2. `evaluate_synthetic pictures --run pic1`, once, when the choice is final.
3. `motion embed --picture pic1`, `motion train --name motion1`, `evaluate_synthetic motion --run motion1`.
4. Wait for `extract` (`extract.log`), then `dedupe`, `train --name face1` (GPU), `evaluate runs/face1/best.pt`.
5. `export_onnx --synthetic pic1 --face face1 --motion motion1`, then rebuild and test the site.
6. README, model card, roadmap status.

`web/public/models/` currently holds an untrained placeholder for the face model. Do not commit it.

## Jobs (12 December 2026, 20:20)

| Job | Log | State |
| --- | --- | --- |
| All downloads | `data_download*.log` | complete |
| Cut video clips | `clips.log` | 2,987 of 3,893, resumable |
| Extract faces | `extract.log` | DeepGuard and THB done, CelebV-HQ 1,024 of 1,961, then xswap, DFF, GAN; resumable |

Since 20:33 `ml/pipeline.ps1` runs every remaining training step by itself (`runs/pipeline.log`, `runs/<step>.log`).
After a restart of the computer, start it again; finished steps are skipped. Live preview: `npm run dev --prefix web -- --port 5180`.

## Agents

| Agent | Task | Result | State |
| --- | --- | --- | --- |
| Watermark and metadata tests | Tests, fixtures, false-positive rates | [agents/watermark-metadata-tests.md](agents/watermark-metadata-tests.md) | done, committed, rerun by hand: 111 of 111 pass |

## Done

- Interface: start page, examination, live call, batch, accuracy; daylight and UV themes; phone layout. Looked at in Edge.
- 132 web tests pass: metadata, watermarks, pixel parity with Python, verdict rules.
- Watermark reader on 300 real photos: no false alarm.
- A Sora video and FLUX and Z-Image pictures are recognised in the real browser app with the published starting weights.

## Measured so far

Preliminary, small samples (27 to 52 real pictures per generator), not to be quoted as results:

| AI-picture expert on | flux | flux2 | gpt_image2 | nano_banana2 | qwen_image | sd35 |
| --- | --- | --- | --- | --- | --- | --- |
| AUC | 0.974 | 0.891 | 0.906 | 0.956 | 0.968 | 0.922 |

At the model's default threshold only 68 to 90 % of real pictures pass, so it needs calibration.

Shrinking the picture model: 8-bit weights changed 2 of 40 verdicts for 25 % less time; half-precision storage halves the
download with a largest logit difference of 0.013. The second one is used.

## Learned the hard way

- On the GTX 1650, train in plain fp32 with the default memory layout (156 images/s). Half precision with channels_last is
  eight times slower, and EfficientNet-B0 gives NaN in half precision.
- 16 GB of memory carry about 6 worker processes. With 9, Windows killed one and the whole pool died.
- The published data sets give the answer away: in DailyBench real photos are 512 px and fakes up to 1056 px; in AIGVDBench
  real clips are 1080p at 30 fps and fakes mostly 8 to 24 fps. `pictures.py` and `clips.py` equalise both classes first.
- The same prompt appears under several generators. Fakes of held-out generators are dropped if their prompt was trained on.
- ONNX Runtime Web starts its threads from the script it lives in. Bundled, that is our own worker, and loading hangs
  without an error. Its loader must stay a separate file (`web/src/lib/worker.js`).
- The FLUX watermark is 46 bits long, not 48: leading zeros are dropped upstream.
