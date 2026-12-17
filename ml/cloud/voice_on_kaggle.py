"""Runs on Kaggle: fetch the speech data, make our own fakes, choose the layers, train and measure the voice expert.

Needs no upload: the code is this public repository, the data are public data
sets. Stops by itself after 11 hours and goes on from an earlier output, like
train_on_kaggle.py.
"""
from __future__ import annotations

import shutil
import sys

import train_on_kaggle as cloud

cloud.EXTRA = {}
STEPS = {
    "voice_data": (["voice_data", "--workers", "4"], []),
    "voice_factory": (["voice_factory"], ["voice_data"]),
    "voice_probe": (["train_voice", "probe"], ["voice_factory"]),
    "voice2": (["train_voice", "train", "--name", "voice2"], ["voice_probe"]),
    "voice_eval": (["train_voice", "evaluate", "--name", "voice2"], ["voice2"]),
}


def main() -> None:
    cloud.keep_results()
    for step in ("voice_data", "voice_factory"):  # their data is not kept between versions
        (cloud.OUTPUT / "runs" / "done" / step).unlink(missing_ok=True)
    worked: dict[str, bool] = {}
    for name, (args, needs) in STEPS.items():
        worked[name] = all(worked.get(n) for n in needs) and cloud.run(name, args)
        if (cloud.WORK / "reports").exists():
            shutil.copytree(cloud.WORK / "reports", cloud.OUTPUT / "reports", dirs_exist_ok=True)
    print("summary:", worked, flush=True)
    if not all(worked.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
