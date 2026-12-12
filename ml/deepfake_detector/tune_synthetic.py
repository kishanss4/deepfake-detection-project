"""Fine-tune the whole-picture expert on recent generators, gently.

The starting weights know 131 older generators, and a small data set would make
them forget. So only the last blocks move, and the result is averaged with the
starting point (Wortsman et al., "Robust fine-tuning of zero-shot models"). The
share of new weights is chosen on validation data plus older generators that are
not trained on here.

Usage:  python -m deepfake_detector.tune_synthetic --name pic1
Writes runs/<name>/best.pt and log.jsonl. Never reads the test or unseen splits.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Sampler

from .paths import RUNS
from .pictures import Collages, EvalPictures, TrainPictures, breadth, stills, video_frames
from .synthetic import SyntheticNet


class Fresh(Sampler):
    """New random keys every epoch."""

    def __init__(self, n: int):
        self.n, self.epoch = n, 0

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return iter(range(1 + self.epoch * self.n, 1 + (self.epoch + 1) * self.n))


@torch.inference_mode()
def scores(net: SyntheticNet, data, device: str, batch: int = 32, workers: int = 2) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    logits, embeddings = [], []
    for x in DataLoader(data, batch, num_workers=workers, pin_memory=device == "cuda"):
        logit, emb, _ = net(x.to(device, non_blocking=True).float())
        logits.append(logit.cpu())
        embeddings.append(emb.cpu())
    return torch.cat(logits).numpy(), torch.cat(embeddings).numpy()


@torch.inference_mode()
def map_auc(net: SyntheticNet, data: Collages, device: str) -> float:
    """How well the map separates generated from real patches, averaged over collages."""
    net.eval()
    out = []
    for x, cover in DataLoader(data, 32, num_workers=2):
        for patches, c in zip(net(x.to(device).float())[2].cpu().numpy(), cover.numpy()):
            clear = (c < 0.1) | (c > 0.9)  # patches on the seam are neither
            if 0 < (c[clear] > 0.5).mean() < 1:
                out.append(roc_auc_score(c[clear] > 0.5, patches[clear]))
    return float(np.mean(out))


def val_frame() -> pd.DataFrame:
    clips = video_frames()
    clips = clips[clips["split"] == "val"]
    clips = clips[clips.groupby("media").cumcount() % 8 == 0]  # two frames of each clip
    still = stills()
    return pd.concat([still[still["split"] == "val"], clips, breadth()], ignore_index=True)


def validate(net, df, data, device) -> dict[str, float]:
    media = df.assign(logit=scores(net, data, device)[0]).groupby(["media", "label", "domain", "generator"], as_index=False)["logit"].mean()
    out = {}
    for (domain, gen), fake in media[media["label"] == 1].groupby(["domain", "generator"]):
        real = media[(media["label"] == 0) & (media["domain"] == domain)]
        out[f"{domain}/{gen}"] = float(roc_auc_score(np.r_[np.zeros(len(real)), np.ones(len(fake))], np.r_[real["logit"], fake["logit"]]))
    domains = {d: float(np.mean([v for k, v in out.items() if k.startswith(d + "/")])) for d in ("picture", "video", "ffhq", "wiki")}
    # Pictures and video count fully, the two old sources together count once.
    return {"mean": (domains["picture"] + domains["video"] + (domains["ffhq"] + domains["wiki"]) / 2) / 3, **domains, **out}


def mixed(start: dict, tuned: dict, share: float) -> dict:
    return {k: torch.lerp(start[k], v, share) if k.startswith("vit.") and v.is_floating_point() else v for k, v in tuned.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--blocks", type=int, default=6, help="how many of the 12 blocks to train")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--draws", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    clips = video_frames()
    data = pd.concat([stills(), clips], ignore_index=True)
    data = data[data["split"] == "train"]
    print(data.groupby(["domain", "label"])["media"].nunique().to_string(), flush=True)
    fresh = Fresh(args.draws)
    loader = DataLoader(TrainPictures(data, args.draws), args.batch, sampler=fresh, num_workers=args.workers,
                        pin_memory=True, drop_last=True, persistent_workers=True)
    val_df = val_frame()
    val_data = EvalPictures(val_df)
    collages = Collages(val_df[val_df["domain"] == "picture"])

    net = SyntheticNet().to(device)
    start = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    log = (out / "log.jsonl").open("a")

    def check(tag: str, **extra) -> dict:
        s = {**validate(net, val_df, val_data, device), "map": map_auc(net, collages, device)}
        log.write(json.dumps({"tag": tag, **extra, "val": s}) + "\n")
        log.flush()
        print(tag, " ".join(f"{k}={v:.4f}" for k, v in s.items()), flush=True)
        return s

    best = check("start")["mean"]
    torch.save({"model": start, "val": best, "share": 0.0}, out / "best.pt")

    net.requires_grad_(False)
    for part in [*net.vit.blocks[-args.blocks:], net.vit.norm, net.vit.fc_norm, net.vit.head, net.patch]:
        part.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    old = [p for n, p in net.vit.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in old if p.ndim > 1], "weight_decay": 0.02, "base": args.lr},
                             {"params": [p for p in old if p.ndim < 2], "weight_decay": 0.0, "base": args.lr},
                             {"params": list(net.patch.parameters()), "weight_decay": 0.0, "base": args.lr * 50}])
    steps, step = len(loader) * args.epochs, 0
    for epoch in range(args.epochs):
        fresh.epoch = epoch
        net.train()
        t0, total = time.time(), 0.0
        for x, y, cover in loader:
            f = min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = g["base"] * max(f, 0.02)
            logit, _, patches = net(x.to(device, non_blocking=True).float())
            whole = F.binary_cross_entropy_with_logits(logit, y.to(device).float() * 0.94 + 0.03)
            local = F.binary_cross_entropy_with_logits(patches, cover.to(device) * 0.94 + 0.03)
            loss = whole + 0.5 * local
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step, total = step + 1, total + loss.item()
            if step % 100 == 0:
                print(f"  step {step}/{steps} loss {total / (step - epoch * len(loader)):.4f} "
                      f"{(step - epoch * len(loader)) * args.batch / (time.time() - t0):.0f} img/s", flush=True)
        check(f"epoch {epoch + 1}", loss=total / len(loader))
    tuned = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    torch.save({"model": tuned}, out / "tuned.pt")
    for share in (0.35, 0.5, 0.65, 0.8, 1.0):
        net.load_state_dict(mixed(start, tuned, share))
        s = check(f"share {share}")
        if s["mean"] > best:
            best = s["mean"]
            torch.save({"model": mixed(start, tuned, share), "val": best, "share": share}, out / "best.pt")
    print(f"best validation mean {best:.4f}")


if __name__ == "__main__":
    main()
