---
name: experiment-loop
description: Use when improving the deepfake model's accuracy, tuning training, or asked to run experiments on ml/. Runs short, equal-cost training experiments one change at a time and keeps only what helps on validation.
---

# Experiment loop

The method of karpathy/autoresearch (one change, fixed budget, one number, keep
or discard), adapted to this repository.

## Rules

1. **One number decides:** `mean` validation AUC in `runs/<name>/log.jsonl`.
2. **Never choose anything by the `test` or `unseen` splits.** They are read once,
   by `deepfake_detector.evaluate`, for the model that ships. Tuning on them makes
   every number in `reports/` worthless.
3. **Do not edit the yardstick** during a loop: `splits.py`, `extract.py`,
   `metrics.py`, `evaluate.py`, and `validate()` in `train.py`.
4. **Equal cost.** Compare runs with the same `--epochs` and `--draws`. The short
   budget is `--epochs 3 --draws 20000`.
5. **One change per run**, named after the change.

## Loop

1. Run the current best configuration at the short budget: that is the baseline.
2. Pick one idea. Prefer ideas aimed at the weakest generator in the last log row.
3. Train: `python -m deepfake_detector.train --name exp-<idea> --epochs 3 --draws 20000 ...`
   Run it in the background, output to `runs/exp-<idea>.log`.
4. Append to `runs/results.tsv`: name, mean AUC, weakest generator and its AUC,
   seconds, keep / discard / crash, what changed.
5. Keep the change only if it beats the baseline by more than 0.002 (about the
   noise between seeds), or matches it with less code. Otherwise revert it.
6. Stop when three ideas in a row are discarded, or at the budget the user set.

Then train the winner at full length, evaluate it once, export it, and run the
parity test before shipping.
