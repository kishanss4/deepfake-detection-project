"""Train and measure the voice expert.

  probe     Which layers, and which starting point? A plain logistic regression
            on the averages of every layer, judged on synthesisers and speakers
            that it never saw. Fast, and nothing can be over-tuned.
  train     Fine-tune the winner with damaged recordings.
  evaluate  Calibrate on validation data, then read the test data once.

Usage:  python -m deepfake_detector.train_voice probe
        python -m deepfake_detector.train_voice train --name voice1
        python -m deepfake_detector.train_voice evaluate --name voice1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .evaluate import calibrate
from .metrics import eer, summary
from .paths import REPORTS, RUNS
from .voice import START, VoiceNet, load_start
from .voice_data import RELATED, EvalVoices, TrainVoices, codec, family, load_manifest, narrow, noise, room

DEEPEST = 12
# Plain functions: Windows cannot send lambdas to worker processes.
def mp3_32k(x, rng): return codec(x, "mp3", 32)
def mp3_48k(x, rng): return codec(x, "mp3", 48)
def messenger(x, rng): return codec(x, "opus", 16)
def telephone(x, rng): return codec(narrow(x, 3400), "opus", 12)
def noise_15db(x, rng): return noise(x, 15, rng, 1)
def echo(x, rng): return room(x, 0.5, rng)


CHANGES = {f.__name__: f for f in (mp3_32k, messenger, telephone, noise_15db, echo)}
KEYS = ["media", "label", "generator", "domain", "group", "split"]


def short(row: dict) -> str:
    """The overall numbers of a result row, without every language."""
    return " ".join(f"{k}={v:.4f}" for k, v in row.items() if k in ("eer", "mean") or k.startswith("all_"))


def device_of() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def by_domain(df: pd.DataFrame, logit: np.ndarray) -> dict[str, float]:
    """AUC within each source and language. "mean" averages the sources, each the mean of its languages,
    so that 45 languages of one source do not outvote a source with one."""
    df = df.assign(logit=logit)
    out = {d: float(roc_auc_score(g["label"], g["logit"])) for d, g in df.groupby("domain") if g["label"].nunique() == 2}
    sources = pd.Series(out).groupby(lambda d: family(d)).mean()
    return {"mean": float(sources.mean()), **{f"all_{k}": float(v) for k, v in sources.items()}, **out}


@torch.inference_mode()
def predict(net: torch.nn.Module, df: pd.DataFrame, device: str, change=None, most: int = 3, batch: int = 32, workers: int = 4) -> np.ndarray:
    """One logit per clip: the mean over its windows."""
    net.eval()
    data, out = EvalVoices(df, change, most), []
    for x in DataLoader(data, batch, num_workers=workers, pin_memory=device == "cuda"):
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            out.append(net(x.to(device)).float().cpu())
    clip = np.array([i for i, _ in data.rows])
    return pd.Series(torch.cat(out).numpy()).groupby(clip).mean().to_numpy()


# --------------------------------------------------------------------------
# Probe


@torch.inference_mode()
def averages(net, data, device: str, workers: int) -> np.ndarray:
    """[item, layer, 2048]: mean and spread over time of every layer."""
    out = []
    for x in DataLoader(data, 32, num_workers=workers):
        x = x[0] if isinstance(x, (list, tuple)) else x
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            states = net(x.to(device))
        out.append(torch.stack([torch.cat([s.float().mean(1), s.float().std(1)], 1) for s in states], 1).half().cpu())
    out = torch.cat(out).float().numpy()
    if not np.isfinite(out).all():  # float16 overflow; GTX 16xx cards also give NaN in float16
        raise FloatingPointError(f"{(~np.isfinite(out)).any(axis=(1, 2)).sum()} of {len(out)} items have non-finite features on {device}")
    return out


def probe(draws: int, workers: int, deepest: int = DEEPEST, starts: tuple[str, ...] = ("base",)) -> None:
    """base: XLS-R as Meta published it, never trained on fakes. "tuned" is a third-party detector, kept only for comparison."""
    device = device_of()
    train, val = TrainVoices(load_manifest(["train"]), draws), load_manifest(["val"])
    y, rows = np.arange(draws) % 2, []
    for start in starts:
        net = load_start(deepest, start).eval().to(device)
        x = averages(net, train, device, workers)
        data = EvalVoices(val, mp3_48k, most=1)
        v = averages(net, data, device, workers)
        for layer in range(1, deepest + 1):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=400)).fit(x[:, layer], y)
            logit = model.decision_function(v[:, layer])
            s = by_domain(val, logit)
            rows.append({"start": start, "layers": layer, "eer": eer(val["label"], logit)[0], **s})
            print(start, layer, short(rows[-1]), flush=True)
        del net
    table = pd.DataFrame(rows)
    # The fewest layers that come within 0.003 of the best: every layer costs 12.6 MB and time in the browser.
    allowed = table[(table["layers"] >= 4) & (table["layers"] <= 9)]
    allowed = allowed if len(allowed) else table  # a short probe (tests) has no depth in that range
    pick = allowed[allowed["mean"] >= allowed["mean"].max() - 0.003].sort_values(["layers", "mean"], ascending=[True, False]).iloc[0]
    out = RUNS / "voice_probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"start": pick["start"], "layers": int(pick["layers"]), "table": rows}, indent=1))
    print(f"choice: {pick['start']}, {int(pick['layers'])} layers")


# --------------------------------------------------------------------------
# Train


def train(name: str, epochs: int, draws: int, batch: int, workers: int, lr: float) -> None:
    torch.manual_seed(0)
    device = device_of()
    choice = json.loads((RUNS / "voice_probe" / "result.json").read_text())
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    val = load_manifest(["val"])
    net = VoiceNet(choice["layers"], load_start(choice["layers"], choice["start"])).to(device)
    for part in (net.backbone.convs, net.backbone.norms):
        part.requires_grad_(False)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    old = [p for p in net.backbone.parameters() if p.requires_grad]
    new = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": old, "base": lr}, {"params": new, "base": 1e-3}], weight_decay=0.01)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    data = TrainVoices(load_manifest(["train"]), draws * epochs)
    loader = DataLoader(data, batch, num_workers=workers, pin_memory=device == "cuda", drop_last=True, prefetch_factor=4 if workers else None)
    per_epoch, best, t0, total = draws // batch, 0.0, time.time(), 0.0
    steps = per_epoch * epochs
    for step, (x, y) in enumerate(loader, 1):
        f = 0.5 * (1 + math.cos(math.pi * step / steps))
        for g, warmup in zip(opt.param_groups, (per_epoch, 100)):  # the new head settles first
            g["lr"] = g["base"] * min(1, step / warmup) * max(f, 0.02)
        net.train()
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            logit = net(x.to(device, non_blocking=True))
        loss = F.binary_cross_entropy_with_logits(logit.float(), y.to(device).float() * 0.94 + 0.03)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(old + new, 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            keep = min(0.999, step / (step + 20))
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, 1 - keep)
        total += loss.item()
        if step % 100 == 0:
            print(f"  step {step}/{steps} loss {total / 100:.4f} {step * batch / (time.time() - t0):.0f} clips/s", flush=True)
            total = 0.0
        if step % per_epoch == 0:
            s = by_domain(val, predict(ema, val, device, mp3_32k, workers=workers))
            with (out / "log.jsonl").open("a") as fh:
                fh.write(json.dumps({"epoch": step // per_epoch, "val": s}) + "\n")
            print(f"epoch {step // per_epoch}", short(s), flush=True)
            if s["mean"] > best:
                best = s["mean"]
                torch.save({"model": {k: v.half() for k, v in ema.state_dict().items()}, "layers": choice["layers"],
                            "start": choice["start"], "val": best}, out / "best.pt")
    print(f"best validation mean {best:.4f}")


# --------------------------------------------------------------------------
# Evaluate


def load_run(name: str) -> VoiceNet:
    state = torch.load(RUNS / name / "best.pt", map_location="cpu", weights_only=True)
    net = VoiceNet(state["layers"])
    net.load_state_dict({k: v.float() for k, v in state["model"].items()})
    return net.eval()


def interval(y: np.ndarray, s: np.ndarray, rounds: int = 500) -> list[float]:
    rng, out = np.random.default_rng(0), []
    real, fake = s[y == 0], s[y == 1]
    for _ in range(rounds):
        a, b = rng.choice(real, len(real)), rng.choice(fake, len(fake))
        out.append(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]))
    return [float(v) for v in np.quantile(out, [0.025, 0.975])]


def evaluate(name: str, workers: int) -> None:
    """Four sets never trained on. test: In-the-Wild, public figures in online videos, the everyday case.
    unseen: 14 services of 2026. mlaad: 79 open synthesisers (MLAAD-tiny). services: six paid services."""
    device, net = device_of(), load_run(name)
    net.to(device)
    val = load_manifest(["val"])
    scale, offset = calibrate(val.assign(logit=predict(net, val, device, workers=workers)))
    print(f"calibration: p = sigmoid({scale:.3f} * logit + {offset:.3f})")
    df = load_manifest(["test", "related"])
    groups = {"test": df["source"] == "wild", "unseen": df["source"] == "commercial", "mlaad": df["source"] == "mlaad",
              "services": df["source"] == "services"}

    def measure(change=None) -> pd.DataFrame:
        return df[KEYS].assign(logit=predict(net, df, device, change, most=6, workers=workers) * scale + offset)

    def overall(media: pd.DataFrame) -> dict:
        return {g: summary(media[m]["label"], media[m]["logit"]) | {"auc_ci95": interval(media[m]["label"].to_numpy(), media[m]["logit"].to_numpy())}
                for g, m in groups.items() if media[m]["label"].nunique() == 2}

    media = measure()
    result = {"run": name, "calibration": {"scale": scale, "offset": offset}, **overall(media), "per_generator": {}}
    for g, m in groups.items():
        part, rows = media[m], []
        real = part[part["label"] == 0]["logit"].to_numpy()
        for gen, fake in part[part["label"] == 1].groupby("generator"):
            v = fake["logit"].to_numpy()
            rows.append({"generator": gen, "domain": "voice", "n_real": len(real), "n_fake": len(v), "fake_recall": float((v > 0).mean()),
                         "real_recall": float((real <= 0).mean()),
                         "auc": float(roc_auc_score(np.r_[np.zeros(len(real)), np.ones(len(v))], np.r_[real, v])),
                         "older_version_in_training": bool(g == "unseen" and RELATED.search(gen))})
        result["per_generator"][g] = rows
        print(g, json.dumps({k: round(v, 4) for k, v in result.get(g, {}).items() if isinstance(v, float)}))
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    real = media[media["label"] == 0]
    result["real_recall_by_domain"] = {d: float((g["logit"] <= 0).mean()) for d, g in real.groupby("domain")}
    print("real passed:", {k: round(v, 3) for k, v in result["real_recall_by_domain"].items()})
    result["corrupted"] = {}
    for label, change in CHANGES.items():
        bad = overall(measure(change))
        result["corrupted"][label] = {g: {k: v[k] for k in ("auc", "balanced_accuracy", "real_recall", "fake_recall")} for g, v in bad.items()}
        print(label, json.dumps(result["corrupted"][label]), flush=True)
    out = REPORTS / "voice"
    out.mkdir(parents=True, exist_ok=True)
    choice = RUNS / "voice_probe" / "result.json"
    if choice.exists():
        result["probe"] = json.loads(choice.read_text())
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    media.to_parquet(out / "scores.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["probe", "train", "evaluate"])
    ap.add_argument("--name", default="voice1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--draws", type=int, default=24_000, help="clips per epoch; for the probe, clips in all")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deepest", type=int, default=DEEPEST)
    ap.add_argument("--starts", nargs="+", choices=list(START), default=["base"])
    args = ap.parse_args()
    if args.task == "probe":
        probe(args.draws, args.workers, args.deepest, tuple(args.starts))
    elif args.task == "train":
        train(args.name, args.epochs, args.draws, args.batch, args.workers, args.lr)
    else:
        evaluate(args.name, args.workers)


if __name__ == "__main__":
    main()
