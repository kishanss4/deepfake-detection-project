"""Train the detector.

Usage:  python -m deepfake_detector.train --name v1 [--backbone ...] [--resume]

Writes runs/<name>/{best.pt,last.pt,log.jsonl}. Model choice uses validation
data only; the test and unseen splits are never read here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import Draws, EvalFaces, TrainFaces, load_manifest
from .metrics import summary, to_media
from .model import DeepfakeNet
from .paths import RUNS


@torch.inference_mode()
def predict(net: torch.nn.Module, data: EvalFaces, device: str, batch: int = 128, workers: int = 4,
            amp: bool = False) -> np.ndarray:
    net.eval()
    out = []
    for x in DataLoader(data, batch, num_workers=workers, pin_memory=device == "cuda"):
        x = x.to(device, non_blocking=True).float()
        with torch.autocast(device, torch.float16, enabled=amp and device == "cuda"):
            out.append(net(x).float().cpu())
    return torch.cat(out).numpy()


def validate(net, df, data, device, amp) -> dict[str, float]:
    """AUC per generator, each against the real media of its own origin."""
    media = to_media(df.assign(logit=predict(net, data, device, amp=amp)))
    scores = {}
    for (domain, gen), fake in media[media["label"] == 1].groupby(["domain", "generator"]):
        real = media[(media["domain"] == domain) & (media["label"] == 0)]
        if len(real) and len(fake):
            y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
            scores[f"{domain}/{gen}"] = summary(y, np.r_[real["logit"], fake["logit"]])["auc"]
    scores["mean"] = float(np.mean(list(scores.values())))
    return scores


def optimiser(net: DeepfakeNet, lr: float, wd: float) -> torch.optim.Optimizer:
    """No weight decay on norms and biases; the new head learns 5x faster."""
    head = {id(p) for p in net.backbone.get_classifier().parameters()}
    groups: dict[tuple[float, float], list] = {}
    for p in net.parameters():
        key = (lr * (5 if id(p) in head else 1), 0.0 if p.ndim < 2 else wd)
        groups.setdefault(key, []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": l, "base_lr": l, "weight_decay": w} for (l, w), ps in groups.items()])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="tf_efficientnetv2_b0.in1k")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--draws", type=int, default=40_000, help="training crops per epoch")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--self-blend", type=float, default=0.4, help="share of fakes made by self-blending")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--amp", action="store_true",
                    help="float16 autocast. Leave off on GTX 16-series cards: there it is 2-8x slower and can give NaN")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt, if there is one")
    args = ap.parse_args()
    args.resume = args.resume and (RUNS / args.name / "last.pt").exists()

    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and args.amp
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    draws = Draws(args.draws)
    loader = DataLoader(
        TrainFaces(load_manifest(["train"]), self_blend_share=args.self_blend), args.batch, sampler=draws,
        num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4,
    )
    val_df = load_manifest(["val"])
    val_data = EvalFaces(val_df)

    net = DeepfakeNet(args.backbone, pretrained=not args.resume).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = optimiser(net, args.lr, args.wd)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    steps, warmup = len(loader) * args.epochs, len(loader) // 2
    epoch0, step, best = 0, 0, 0.0
    if args.resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"]), ema.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"]), scaler.load_state_dict(state["scaler"])
        epoch0, step, best = state["epoch"], state["step"], state["best"]
        print(f"resumed at epoch {epoch0}, best {best:.4f}", flush=True)

    for epoch in range(epoch0, args.epochs):
        draws.epoch = epoch
        net.train()
        t0, total, seen, skipped = time.time(), 0.0, 0, 0
        for x, y in loader:
            f = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * max(f, 0.01)
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True).float()
            with torch.autocast(device, torch.float16, enabled=amp):
                logit = net(x)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y * (1 - args.smoothing) + args.smoothing / 2)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                if skipped > 50:
                    raise RuntimeError("loss is not finite; rerun without --amp or with a lower --lr")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            decay = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                    a.lerp_(b, 1 - decay) if a.is_floating_point() else a.copy_(b)
            total, seen = total + loss.item(), seen + 1
            if seen % 200 == 0:
                print(f"  epoch {epoch + 1} {seen}/{len(loader)} loss {total / seen:.4f} "
                      f"{seen * args.batch / (time.time() - t0):.0f} img/s", flush=True)
        train_s = time.time() - t0
        scores = validate(ema, val_df, val_data, device, amp)
        best_now = scores["mean"] > best
        best = max(best, scores["mean"])
        row = {"epoch": epoch + 1, "loss": total / max(seen, 1), "skipped": skipped, "train_s": round(train_s), "val": scores}
        with (out / "log.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"epoch {epoch + 1}: loss {row['loss']:.4f} val AUC {scores['mean']:.4f} "
              f"{' '.join(f'{k}={v:.3f}' for k, v in scores.items() if k != 'mean')} ({train_s:.0f}s)", flush=True)
        ckpt = {"backbone": args.backbone, "model": ema.state_dict(), "epoch": epoch + 1, "val": scores["mean"]}
        if best_now:
            torch.save(ckpt, out / "best.pt")
        torch.save({**ckpt, "net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "best": best}, out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")


if __name__ == "__main__":
    main()
