"""Runs on Kaggle: rebuild the project folder from the data set, then train every expert.

The steps are those of ml/pipeline.ps1. A step that fails does not stop steps
that do not need it. Results are in runs/ of the notebook's output.

Kaggle ends a session after 12 hours, so this stops by itself after 11. To go
on, add the output of that version as a second input and run again: finished
steps are skipped and the face model continues from its last epoch.
Never reads the test or unseen splits for a choice; evaluation is separate.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

INPUT = Path(os.environ.get("UNDERLIGHT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("UNDERLIGHT_WORK", "/kaggle/temp/underlight"))
OUTPUT = Path(os.environ.get("UNDERLIGHT_OUTPUT", "/kaggle/working"))
HOURS = 11
STARTED = time.time()
EXTRA = {"embeddings.npy": "clips", "embeddings.parquet": "clips", "excluded.txt": "faces"}  # results outside runs/

STEPS = {  # name: (arguments, steps that must have worked)
    "pic1": (["tune_synthetic", "--name", "pic1", "--epochs", "8", "--draws", "8000"], []),
    "embed": (["motion", "embed", "--picture", "pic1"], ["pic1"]),
    "motion1": (["motion", "train", "--name", "motion1"], ["embed"]),
    "dedupe": (["dedupe"], []),
    "face1": (["train", "--name", "face1", "--workers", "4", "--resume"], ["dedupe"]),
}


def rebuild() -> None:
    """Data stays where Kaggle mounts it, read-only. Folders that are written to are real ones."""
    packs = {p.name: p for p in INPUT.rglob("*.pack")}
    for name in ("code.pack", "pictures.pack"):
        if name not in packs:
            sys.exit(f"{name} not found under {INPUT}. Add the data set to this notebook with Add Input.")
        with zipfile.ZipFile(packs[name]) as zf:
            zf.extractall(WORK)
    for src in packs["code.pack"].parent.glob("*__*"):
        folder, name = src.name.split("__", 1)
        dst = WORK / "data" / folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError:  # Windows, when testing this script there
                os.link(src, dst)
    keep_results()


def keep_results() -> None:
    runs = OUTPUT / "runs"  # in the output folder, so that Kaggle keeps it
    runs.mkdir(parents=True, exist_ok=True)
    if not (WORK / "runs").exists():
        try:
            (WORK / "runs").symlink_to(runs, target_is_directory=True)
        except OSError:
            (WORK / "runs").mkdir()
    for old in INPUT.rglob("runs"):  # an earlier version of this notebook
        if (old / "done").is_dir():
            print("continuing from", old, flush=True)
            shutil.copytree(old, runs, dirs_exist_ok=True)
            for name, folder in EXTRA.items():
                if (old.parent / name).exists():
                    shutil.copy(old.parent / name, WORK / "data" / folder / name)


def run(name: str, args: list[str]) -> bool:
    log, done = OUTPUT / "runs" / f"{name}.log", OUTPUT / "runs" / "done" / name
    if done.exists():
        print(f"== {name} was done before", flush=True)
        return True
    left = HOURS * 3600 - (time.time() - STARTED)
    if left < 60:
        print(f"== {name} not started, out of time", flush=True)
        return False
    start = time.time()
    print(f"== {name}", flush=True)
    with log.open("a", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "-u", "-m", f"deepfake_detector.{args[0]}", *args[1:]], cwd=WORK / "ml",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        alarm = threading.Timer(left, p.terminate)
        alarm.start()
        for line in p.stdout:
            fh.write(line)
            fh.flush()
            print(line, end="", flush=True)
    ok = p.wait() == 0
    alarm.cancel()
    if ok:
        done.parent.mkdir(exist_ok=True)
        done.touch()
    free = shutil.disk_usage(WORK if WORK.exists() else OUTPUT).free / 1e9
    print(f"== {name} {'done' if ok else 'FAILED'} after {(time.time() - start) / 60:.1f} min, {free:.1f} GB free", flush=True)
    return ok


def keep() -> None:
    """Kaggle keeps only the output folder."""
    for name, folder in EXTRA.items():
        src = WORK / "data" / folder / name
        if src.exists():
            shutil.copy(src, OUTPUT / name)


def main() -> None:
    rebuild()
    import torch
    if not torch.cuda.is_available():
        sys.exit("No GPU. Choose GPU T4 under Settings, Accelerator.")
    print(torch.cuda.get_device_name(0), "torch", torch.__version__, "cpus", os.cpu_count(), flush=True)
    torch.ones(8, device="cuda").sum().item()  # fails at once if this torch does not support the card
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.32", "onnxruntime", "av"], check=False)
    worked: dict[str, bool] = {}
    for name, (args, needs) in STEPS.items():
        worked[name] = all(worked.get(n) for n in needs) and run(name, args)
        keep()
    print("summary:", worked, flush=True)
    if not all(worked.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
