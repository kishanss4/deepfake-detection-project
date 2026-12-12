# Worklog

The live state of the rebuild, kept so that work can resume after any interruption.
The plan is in [04-roadmap.md](04-roadmap.md). Findings of helper agents are in [agents/](agents/).

## Resume here

1. Finish the interface: `web/src/ui/style.css`, `web/src/ui/Accuracy.jsx`, then build and look at it in a browser.
2. When THB and CelebV-HQ are complete: `extract`, `dedupe`, `train`, `evaluate` (all `python -m deepfake_detector.<name>` from `ml/`).
3. Full DailyBench evaluation of the AI-picture expert; it raises too many false alarms at its default threshold.
4. `motion.py`, `export_onnx.py`, parity tests, `vercel.json`, README.

## Running jobs (12 December 2026, 14:05)

| Job | Command (from `ml/`) | Log | State |
| --- | --- | --- | --- |
| Talking heads and the rest | `download thb celebvhq deepguard xswap gan dff` | `data_download.log` | THB 1963 of 2997 files |
| GAN images | `download dff gan` | `data_download2.log` | DFF complete, GAN running |
| AI pictures | `download_synthetic aiimage` | `data_download3.log` | more than half of the sample |
| AI videos | `download_synthetic aivideo` | `data_download4.log` | starts when AI pictures finish |

Downloads resume: running the same command again continues where it stopped.

## Agents

| Agent | Task | Result file | State |
| --- | --- | --- | --- |
| Watermark and metadata tests | Tests, fixtures, false-positive rates | [agents/watermark-metadata-tests.md](agents/watermark-metadata-tests.md) | running |

## Measured so far

Preliminary, small samples (27 to 52 real pictures per generator), not to be quoted as results:

| AI-picture expert on | flux | flux2 | gpt_image2 | nano_banana2 | qwen_image | sd35 |
| --- | --- | --- | --- | --- | --- | --- |
| AUC | 0.974 | 0.891 | 0.906 | 0.956 | 0.968 | 0.922 |

At the model's default threshold only 68 to 90 % of real pictures pass, so it needs calibration.

## Learned the hard way

- On the GTX 1650, train in plain fp32 with the default memory layout (156 images/s). Half precision with channels_last is eight times slower, and EfficientNet-B0 gives NaN in half precision.
- The FLUX watermark is 46 bits long, not 48: leading zeros are dropped upstream.
- Real videos in AIGVDBench are about 20 times larger than the fakes. Re-encode them all the same way before training, or the model learns the file size.
