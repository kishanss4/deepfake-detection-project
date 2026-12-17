"""Speech data for the voice expert: download, clean, split, damage.

  mlaad       MLAAD-tiny: 64 English and 15 German synthesisers, with the
              audiobooks and speeches they were cloned from (CC BY-NC 4.0)
  wild        In-the-Wild: 58 public figures, real and faked, from online
              videos (CC BY-SA 4.0)
  services    Six paid voice services and YouTube recordings (CC BY 4.0)
  commercial  Commercial-Voices-2026-mini: 14 services of 2026 and openly
              licensed speech.
  These four are only tested on, never trained on (docs/05-voice-data.md).
  Training data comes from voice_sources.py (YODAS2, VoxLingua107, ASVspoof 5,
  WaveFake) and from our own fakes made by voice_factory.py.

Real and fake of one source get the same treatment: the silence around speech
is cut off, everything becomes 16 kHz mono, and loudness, bandwidth and codec
are randomised in training. Language and origin say nothing about the label,
because real and fake are drawn evenly within each source and language.

Usage:  python -m deepfake_detector.voice_data [--sources mlaad services]
Writes  data/voice/<source>.bin (16 bit samples) and <source>.parquet
"""
from __future__ import annotations

import argparse
import io
import itertools
import re
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import onnxruntime as ort
import pandas as pd
from torch.utils.data import Dataset

from .paths import ASSETS, DATA, RAW
from .splits import hash_split
from .voice import RATE, WINDOW, windows

VOICE = DATA / "voice"
LONGEST = 10 * RATE  # kept of each clip in training sources
SHORTEST = int(1.5 * RATE)
SEED = 0

# Synthesisers that are never trained on. Validation measures unknown voices.
HELD_OUT = {"VoxCPM-0.5B", "VoxCPM-1.5", "Spark-TTS-0.5B", "Llasa-8B", "Llasa-1B-Multilingual", "FishTTS", "Openaudio-S1-Mini",
            "Kyutai-TTS", "Index-TTS-1.5", "Index-TTS-2.0", "Higgs-Audio-V2", "Kani-TTS-370M", "sesame_csm"}
SERVICES = {"po": "amazon_polly", "el": "elevenlabs", "hg": "kokoro", "hu": "hume", "lv": "luvvoice", "sp": "speechify"}
# Services of the final test of which an older version is in the training data.
RELATED = re.compile(r"eleven|minimax|chatterbox|vibevoice", re.I)


@lru_cache(1)
def _zip(path: str) -> zipfile.ZipFile:
    """Opened once per process: listing the 31,000 files inside takes longer than reading one."""
    return zipfile.ZipFile(path)


@dataclass
class Clip:
    source: str
    media: str
    label: int
    generator: str
    domain: str  # real and fake are balanced within it
    group: str   # what must stay in one split
    split: str
    path: str = ""
    member: str = ""  # inside a zip file
    data: bytes = b""
    text: str = ""      # what is said, where known; voice cloning reads it
    language: str = ""

    def read(self) -> bytes:
        if self.data:
            return self.data
        if self.member:
            return _zip(self.path).read(self.member)
        return Path(self.path).read_bytes()


# --------------------------------------------------------------------------
# Sources


def _fetch(repo: str, **kwargs) -> Path:
    """Thousands of small files run into the limits for anonymous users, so wait and go on where it stopped."""
    from huggingface_hub import snapshot_download
    for attempt in range(20):
        try:
            return Path(snapshot_download(repo, repo_type="dataset", local_dir=RAW / "voice" / repo.split("/")[1], max_workers=8, **kwargs))
        except Exception as error:  # the library raises many kinds for a refused or broken connection
            if attempt == 19:
                raise
            print(f"{repo}: {type(error).__name__}, trying again in 90 s", flush=True)
            time.sleep(90)


def mlaad() -> list[Clip]:
    """The same sentence exists in the original and from several synthesisers, so it decides the split."""
    root, out = _fetch("mueller91/MLAAD-tiny"), []
    for path in sorted(root.glob("*/**/*.wav")):
        part = path.relative_to(root).parts
        fake, language = part[0] == "fake", part[1]
        generator = part[2] if fake else "real"
        split = hash_split("say:" + path.stem, val=0.15, test=0.0)
        if generator in HELD_OUT:
            if split == "train":
                continue
        elif fake and split == "val":
            split = "known"  # known synthesiser, new sentence: not used for choices
        out.append(Clip("mlaad", "/".join(part), int(fake), generator, f"mlaad_{language}", path.stem, split, str(path)))
    return out


def wild() -> list[Clip]:
    path = _fetch("mueller91/In-The-Wild") / "release_in_the_wild.zip"
    with zipfile.ZipFile(path) as zf:
        meta = next(n for n in zf.namelist() if n.endswith("meta.csv"))
        df = pd.read_csv(io.BytesIO(zf.read(meta)))
    out = []
    for file, speaker, label in df[["file", "speaker", "label"]].itertuples(index=False, name=None):
        out.append(Clip("wild", f"wild/{file}", int(label == "spoof"), "in_the_wild" if label == "spoof" else "real", "wild",
                        speaker, hash_split("who:" + speaker, val=0.12, test=0.5), str(path), meta.rsplit("/", 1)[0] + "/" + file))
    return out


def services() -> list[Clip]:
    root, out = _fetch("garystafford/deepfake-audio-detection", allow_patterns=["fake/*", "real/*"]), []
    for path in sorted(root.glob("*/*.flac")):
        fake = path.parent.name == "fake"
        take = re.sub(r"(_c|_p\d+)?_part_\d+$", "", path.stem)  # pieces of one recording
        generator = SERVICES.get(path.stem[:2], "other") if fake else "real"
        out.append(Clip("services", f"services/{path.stem}", int(fake), generator, "services", take,
                        hash_split("take:" + take, val=0.15, test=0.0), str(path)))
    return out


def commercial() -> list[Clip]:
    root, out = _fetch("wasitaigeneratedcom/commercial-voices-2026-mini"), []
    df = pd.read_csv(root / "metadata.csv")
    for r in df.itertuples():
        fake = r.label == "ai"
        out.append(Clip("commercial", f"commercial/{r.file}", int(fake), r.system if fake else "real", f"commercial_{r.language}",
                        r.file, "related" if fake and RELATED.search(r.system) else "test", str(root / "audio" / Path(r.file).name)))
    return out


TEST_ONLY = {"mlaad", "services", "wild", "commercial"}
SOURCES = {"mlaad": mlaad, "services": services, "wild": wild, "commercial": commercial}

from .voice_sources import SOURCES as OPEN_SOURCES  # noqa: E402  (it imports Clip from here when it runs)

SOURCES |= OPEN_SOURCES


# --------------------------------------------------------------------------
# Cleaning


def decode(data: bytes, longest: float = 60) -> np.ndarray:
    """Any audio or video file -> mono float32 at 16 kHz."""
    parts, n = [], 0
    with av.open(io.BytesIO(data)) as box:
        to16k = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        for frame in box.decode(audio=0):
            for piece in to16k.resample(frame):
                parts.append(piece.to_ndarray()[0])
                n += len(parts[-1])
            if n > longest * RATE:
                break
        parts += [p.to_ndarray()[0] for p in to16k.resample(None)]
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


class SpeechFinder:
    """Silero VAD (MIT): the probability of speech for every 32 ms."""

    STEP, CONTEXT = 512, 64

    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(ASSETS / "silero_vad.onnx"), options, providers=["CPUExecutionProvider"])

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        state, sr = np.zeros((2, 1, 128), np.float32), np.array(RATE, np.int64)
        peak = np.abs(wave).max() if len(wave) else 0
        wave = np.concatenate([np.zeros(self.CONTEXT, np.float32), wave / max(peak, 1e-4) * 0.8]).astype(np.float32)
        out = []
        for s in range(self.CONTEXT, len(wave) - self.STEP + 1, self.STEP):
            p, state = self.net.run(None, {"input": wave[None, s - self.CONTEXT : s + self.STEP], "state": state, "sr": sr})
            out.append(p[0, 0])
        return np.array(out, np.float32)


def speech_only(wave: np.ndarray, speech: np.ndarray, pause: float = 0.3) -> np.ndarray:
    """Cut silence at the ends and shorten pauses, so that their length cannot give a synthesiser away."""
    step, keep = SpeechFinder.STEP, speech > 0.5
    reach = round(pause / 2 * RATE / step)
    for i in np.flatnonzero(speech > 0.5):
        keep[max(0, i - reach) : i + reach + 1] = True
    return wave[: len(keep) * step].reshape(-1, step)[keep].ravel() if keep.any() else wave[:0]


_finder: SpeechFinder | None = None


def clean(clip: Clip) -> bytes:
    global _finder
    _finder = _finder or SpeechFinder()
    try:
        wave = decode(clip.read())
    except (av.error.FFmpegError, ValueError, IndexError):
        return b""
    wave = speech_only(wave, _finder(wave))[: None if clip.source == "commercial" else LONGEST]
    if len(wave) < SHORTEST:
        return b""
    return (wave / np.abs(wave).max() * 32000).round().astype(np.int16).tobytes()


def build(source: str, workers: int, limit: int | None) -> None:
    """Clean every clip of a source into data/voice/<source>.bin and .parquet. Sources may be lists or streams."""
    target = VOICE / f"{source}.parquet"
    if target.exists():
        return print(f"{source}: complete")
    VOICE.mkdir(parents=True, exist_ok=True)
    clips = SOURCES[source]()
    if limit:
        clips = itertools.islice(clips, limit) if not isinstance(clips, list) else \
            [clips[i] for i in np.random.default_rng(0).permutation(len(clips))[:limit]]
    rows, offset, n = [], 0, 0
    keys = ("source", "media", "label", "generator", "domain", "group", "split", "text", "language")
    with ProcessPoolExecutor(workers) as pool, (VOICE / f"{source}.bin.part").open("wb") as fh:
        clips = iter(clips)
        while chunk := list(itertools.islice(clips, 256)):  # a stream is never held whole in memory
            for clip, data in zip(chunk, pool.map(clean, chunk, chunksize=8)):
                n += 1
                if data:
                    if source in TEST_ONLY and clip.split != "related":
                        clip.split = "test"
                    rows.append({k: getattr(clip, k) for k in keys} | {"offset": offset // 2, "samples": len(data) // 2})
                    fh.write(data)
                    offset += len(data)
                if n % 2000 == 0:
                    print(f"[{source}] {n} clips, {len(rows)} kept, {offset / 1e9:.2f} GB", flush=True)
    (VOICE / f"{source}.bin.part").replace(VOICE / f"{source}.bin")
    df = pd.DataFrame(rows)
    df.to_parquet(target)  # written last: its presence means the source is complete
    print(f"[{source}] {n} files, {len(df)} with enough speech, {offset / 1e9:.2f} GB")
    print(df.groupby(["split", "domain", "label"]).size().to_string(), flush=True)


def load_manifest(splits: list[str] | None = None) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in sorted(VOICE.glob("*.parquet"))], ignore_index=True)
    return (df[df["split"].isin(splits)] if splits else df).reset_index(drop=True)


# --------------------------------------------------------------------------
# Damage: what recordings go through before someone checks them


def codec(wave: np.ndarray, name: str, kbit: int) -> np.ndarray:
    """Once through a real encoder and back, same length."""
    kind, form, rate = {"mp3": ("libmp3lame", "mp3", 16_000), "opus": ("libopus", "ogg", 16_000), "aac": ("aac", "adts", 16_000)}[name]
    buf = io.BytesIO()
    with av.open(buf, "w", format=form) as box:
        stream = box.add_stream(kind, rate=rate, layout="mono")
        stream.codec_context.bit_rate = kbit * 1000
        pcm = (np.clip(wave, -1, 1) * 32767).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm[None], format="s16", layout="mono")
        frame.sample_rate = rate
        to = av.AudioResampler(format=stream.codec_context.format.name, layout="mono", rate=rate, frame_size=stream.codec_context.frame_size or 960)
        for piece in [*to.resample(frame), *to.resample(None)]:
            box.mux(stream.encode(piece))
        box.mux(stream.encode(None))
    out = decode(buf.getvalue())
    return np.pad(out, (0, max(0, len(wave) - len(out))))[: len(wave)]


def narrow(wave: np.ndarray, top: float) -> np.ndarray:
    """Remove everything above a frequency, as telephones and low bit rates do."""
    f = np.fft.rfft(wave)
    hz = np.fft.rfftfreq(len(wave), 1 / RATE)
    return np.fft.irfft(f * np.clip((top + 200 - hz) / 200, 0, 1), len(wave)).astype(np.float32)


def noise(wave: np.ndarray, db: float, rng: np.random.Generator, colour: float = 0.0) -> np.ndarray:
    n = rng.normal(size=len(wave))
    if colour:
        f = np.fft.rfft(n)
        n = np.fft.irfft(f / np.maximum(np.arange(len(f)), 8) ** (colour / 2), len(wave))
    level = np.sqrt((wave**2).mean() / (n**2).mean() / 10 ** (db / 10))
    return (wave + n * level).astype(np.float32)


def room(wave: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(seconds * RATE)
    echo = rng.normal(size=n) * np.exp(-6.9 * np.arange(n) / n) * rng.uniform(0.02, 0.12)
    echo[0] = 1
    size = len(wave) + n
    return np.fft.irfft(np.fft.rfft(wave, size) * np.fft.rfft(echo, size), size)[: len(wave)].astype(np.float32)


def damage(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same for real and fake."""
    if rng.random() < 0.2:
        wave = room(wave, rng.uniform(0.1, 0.7), rng)
    if rng.random() < 0.35:
        wave = noise(wave, rng.uniform(8, 35), rng, rng.choice([0, 1, 2]))
    if rng.random() < 0.35:
        wave = narrow(wave, rng.uniform(3400, 7500))
    wave = wave / max(np.abs(wave).max(), 1e-4) * rng.uniform(0.1, 1)
    if rng.random() < 0.5:
        name = rng.choice(["mp3", "opus", "aac"])
        wave = codec(wave, name, int(rng.choice({"mp3": [16, 24, 32, 64, 128], "opus": [8, 12, 16, 24, 48], "aac": [24, 32, 64, 96]}[name])))
    return wave


class Samples:
    """Random access to the stored clips; files are mapped lazily in each worker."""

    def __init__(self, df: pd.DataFrame):
        self.where = list(df[["source", "offset", "samples"]].itertuples(index=False, name=None))
        self.maps: dict[str, np.memmap] = {}

    def __getstate__(self):
        return {"where": self.where, "maps": {}}

    def read(self, i: int) -> np.ndarray:
        source, offset, n = self.where[i]
        if source not in self.maps:
            self.maps[source] = np.memmap(VOICE / f"{source}.bin", np.int16, "r")
        return self.maps[source][offset : offset + n].astype(np.float32) / 32768


def family(domain: str) -> str:
    """'yodas_ja' -> 'yodas': the source a domain belongs to."""
    return domain.split("_")[0]


class TrainVoices(Dataset):
    """Source -> real or fake -> synthesiser -> clip -> four seconds."""

    # Share of draws per source; within a source every language counts the same.
    SHARE = {"yodas": 0.35, "voxlingua": 0.25, "asvspoof5": 0.25, "wavefake": 0.15}

    def __init__(self, df: pd.DataFrame, draws: int):
        self.samples, self.draws = Samples(df), draws
        self.pools = {d: [[g.index.to_numpy() for _, g in part[part["label"] == y].groupby("generator")] for y in (0, 1)]
                      for d, part in df.groupby("domain") if part["label"].nunique() == 2}
        self.domains = sorted(d for d in self.pools if family(d) in self.SHARE)
        count = pd.Series([family(d) for d in self.domains]).value_counts()
        share = np.array([self.SHARE[family(d)] / count[family(d)] for d in self.domains])
        self.share = share / share.sum()

    def __len__(self) -> int:
        return self.draws

    def __getitem__(self, key: int) -> tuple[np.ndarray, float]:
        rng = np.random.default_rng([SEED, key])
        label = key % 2
        pools = self.pools[str(rng.choice(self.domains, p=self.share))][label]
        pool = pools[rng.integers(len(pools))]
        wave = self.samples.read(int(pool[rng.integers(len(pool))]))
        if len(wave) < WINDOW:
            wave = np.tile(wave, -(-WINDOW // len(wave)))
        s = rng.integers(len(wave) - WINDOW + 1)
        return np.ascontiguousarray(damage(wave[s : s + WINDOW], rng), np.float32), float(label)


class EvalVoices(Dataset):
    """Windows of each clip, in order. `rows` tells which clip a window belongs to."""

    def __init__(self, df: pd.DataFrame, change=None, most: int = 3):
        self.samples, self.change = Samples(df), change
        self.rows = [(i, k) for i, n in enumerate(df["samples"]) for k in range(len(windows(np.zeros(n, np.int8), most)))]
        self.most = most

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, j: int) -> np.ndarray:
        i, k = self.rows[j]
        wave = windows(self.samples.read(i), self.most)[k]
        if self.change:
            wave = self.change(wave, np.random.default_rng(zlib.crc32(f"{i}:{k}".encode())))
        return np.ascontiguousarray(wave, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="only a few clips of each source, for a test")
    args = ap.parse_args()
    for source in args.sources:
        build(source, args.workers, args.limit)


if __name__ == "__main__":
    main()
