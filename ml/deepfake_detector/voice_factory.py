"""Our own fakes: genuine clips copied through neural vocoders and audio codecs.

Every fake has a genuine twin with the same speaker, words, language and split.
What differs is only how the waveform was made, so that is what the model has
to learn. Ideas: Wang and Yamagishi (arXiv 2210.10570, 2309.06014) train on
vocoded copies of genuine speech; CodecFake (arXiv 2406.08112, 2501.08238)
finds codec copies carry over to unseen generators better than vocoders alone.

  maker      family   licence     use
  vocos      vocoder  MIT         train
  encodec    codec    MIT         train, at 1.5 to 12 kbit/s
  dac        codec    MIT         train, with 4 to 12 of its codebooks
  snac       codec    MIT         train
  mimi       codec    CC BY 4.0   validation only: a codec family never trained on

Fakes of training makers are made from training clips, fakes of validation
makers from validation clips, so validation measures an unknown maker on
unknown recordings. Voice-cloning TTS is added in a later step.

Usage:  python -m deepfake_detector.voice_factory [--makers vocos mimi] [--per-domain 150]
Reads   data/voice/<source>.parquet of the genuine sources (yodas, voxlingua)
Writes  data/voice/made_<maker>.bin and .parquet, read like any other source
"""
from __future__ import annotations

import argparse
import time
from math import gcd

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from .voice import RATE
from .voice_data import VOICE, Samples, load_manifest

GENUINE = ["yodas", "voxlingua"]
SEED = 0


def resample(wave: np.ndarray, a: int, b: int) -> np.ndarray:
    g = gcd(a, b)
    return resample_poly(wave, b // g, a // g).astype(np.float32)


class Maker:
    """Copies a 16 kHz waveform through a network that works at `rate`."""

    rate = 24_000
    held_out = False

    def __init__(self, device: str):
        self.device = device

    def copy(self, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:  # [1, 1, n] -> [1, 1, m]
        raise NotImplementedError

    @torch.inference_mode()
    def __call__(self, wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = torch.from_numpy(resample(wave, RATE, self.rate))[None, None].to(self.device)
        y = self.copy(x, rng).float().reshape(-1).cpu().numpy()
        y = resample(y, self.rate, RATE)[: len(wave)]
        # Some networks return a few samples fewer. The same length as the twin, so that length tells nothing.
        return np.pad(y, (0, len(wave) - len(y)), mode="reflect") if len(y) < len(wave) else y


class Vocos(Maker):
    def __init__(self, device):
        super().__init__(device)
        from vocos import Vocos as Net
        self.net = Net.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

    def copy(self, x, rng):
        return self.net.decode(self.net.feature_extractor(x[:, 0]))


class Encodec(Maker):
    def __init__(self, device):
        super().__init__(device)
        from transformers import EncodecModel
        self.net = EncodecModel.from_pretrained("facebook/encodec_24khz").to(device).eval()

    def copy(self, x, rng):
        code = self.net.encode(x, bandwidth=float(rng.choice([1.5, 3.0, 6.0, 12.0])))
        return self.net.decode(code.audio_codes, code.audio_scales)[0]


class Dac(Maker):
    rate = 16_000

    def __init__(self, device):
        super().__init__(device)
        from transformers import DacModel
        self.net = DacModel.from_pretrained("descript/dac_16khz").to(device).eval()

    def copy(self, x, rng):
        code = self.net.encode(x, n_quantizers=int(rng.integers(4, 13)))
        return self.net.decode(code.quantized_representation).audio_values


class Snac(Maker):
    def __init__(self, device):
        super().__init__(device)
        from snac import SNAC
        self.net = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device).eval()

    def copy(self, x, rng):
        return self.net.decode(self.net.encode(x))


class Mimi(Maker):
    held_out = True

    def __init__(self, device):
        super().__init__(device)
        from transformers import MimiModel
        self.net = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()

    def copy(self, x, rng):
        code = self.net.encode(x, num_quantizers=int(rng.choice([8, 16, 32])))
        return self.net.decode(code.audio_codes).audio_values


MAKERS = {"vocos": Vocos, "encodec": Encodec, "dac": Dac, "snac": Snac, "mimi": Mimi}


def twins(genuine: pd.DataFrame, maker: str, split: str, per_domain: int) -> pd.DataFrame:
    """Which genuine clips get a copy: up to `per_domain` of each source and language, each maker its own."""
    part = genuine[(genuine["split"] == split) & (genuine["label"] == 0)]
    rng = np.random.default_rng([SEED, sum(map(ord, maker))])
    picked = [index[np.sort(rng.permutation(len(index))[:per_domain])] for _, index in sorted(part.groupby("domain").indices.items())]
    return part.iloc[np.concatenate(picked)].reset_index(drop=True) if picked else part.iloc[:0]


def make(name: str, per_domain: int, device: str) -> None:
    target = VOICE / f"made_{name}.parquet"
    if target.exists():
        return print(f"made_{name}: complete")
    genuine = load_manifest()
    genuine = genuine[genuine["source"].isin(GENUINE)].reset_index(drop=True)
    maker = MAKERS[name](device)
    split = "val" if maker.held_out else "train"
    todo = twins(genuine, name, split, per_domain)
    samples = Samples(todo)
    rows, offset, t0 = [], 0, time.time()
    with (VOICE / f"made_{name}.bin.part").open("wb") as fh:
        for i, clip in enumerate(todo.itertuples(index=False)):
            rng = np.random.default_rng([SEED, sum(map(ord, name)), i])
            wave = maker(samples.read(i), rng)
            peak = np.abs(wave).max()
            if not np.isfinite(wave).all() or peak < 1e-4:
                continue
            data = (wave / peak * 32000).round().astype(np.int16).tobytes()  # the same loudness as voice_data.clean
            rows.append({"source": f"made_{name}", "media": f"made/{name}/{clip.media}", "label": 1, "generator": name,
                         "domain": clip.domain, "group": clip.group, "split": split, "text": clip.text,
                         "language": clip.language, "offset": offset // 2, "samples": len(data) // 2})
            fh.write(data)
            offset += len(data)
            if (i + 1) % 1000 == 0:
                print(f"[{name}] {i + 1} of {len(todo)}, {(i + 1) / (time.time() - t0):.1f} clips/s", flush=True)
    (VOICE / f"made_{name}.bin.part").replace(VOICE / f"made_{name}.bin")
    pd.DataFrame(rows).to_parquet(target)  # last: its presence means complete
    print(f"[{name}] {len(rows)} fakes from {len(todo)} genuine clips, {split}, {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--makers", nargs="+", choices=list(MAKERS), default=list(MAKERS))
    ap.add_argument("--per-domain", type=int, default=150)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    failed = []
    for name in args.makers:
        # One maker that will not load (a library version on the cloud machine) should not
        # throw away the others, nor the hour of downloads before them.
        try:
            make(name, args.per_domain, device)
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"!! MAKER FAILED: {name}: {type(e).__name__}: {e}", flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
    if failed:
        print(f"!! without {', '.join(failed)}: the fakes of those makers are missing", flush=True)
    if len(failed) == len(args.makers):
        raise SystemExit("no maker worked")


if __name__ == "__main__":
    main()
