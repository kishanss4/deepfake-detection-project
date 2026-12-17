"""Open speech data for the voice expert, read straight from where it is published.

  yodas       YODAS2: speech from Creative Commons YouTube videos, many languages,
              with timed transcripts (CC BY 3.0). Real only; our own fakes are
              made from it by voice_factory.py.
  voxlingua   VoxLingua107: YouTube speech in 107 languages (CC BY 4.0). Real only.
  asvspoof5   ASVspoof 5: crowdsourced English speech and 16 attacks of its
              training and development sets (ODC-By 1.0). The training set's
              attacks A01-A08 are trained on; the development set's A09-A16 are
              only used for validation.
  wavefake    WaveFake: vocoded copies of LJSpeech (English) and JSUT
              (Japanese) (CC BY-SA 4.0), with LJSpeech itself as the real half.

Nothing is downloaded whole that is not needed whole: zip members are read with
HTTP range requests, and the tar archives are streamed once and never stored.
See docs/05-voice-data.md for why these sources and which are kept for tests.
"""
from __future__ import annotations

import io
import json
import re
import tarfile
import time
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterator

import numpy as np

from .splits import hash_split

SEED = 0

# YODAS2 shard groups ("xx000" holds videos with subtitles written by people) and
# VoxLingua107 codes. Wide on purpose: the first voice model failed on speech from
# sources and languages it had not heard. Neither list contains anything of the
# four corpora behind the test set's genuine clips (VoxPopuli, LibriTTS, MLS, FLEURS).
YODAS_LANGUAGES = ["en", "de", "fr", "es", "it", "pt", "nl", "pl", "ru", "uk", "cs", "sv", "fi", "da", "no", "el", "hu", "ro",
                   "bg", "hr", "sk", "tr", "ar", "fa", "iw", "hi", "bn", "ur", "ta", "te", "mr", "ml", "th", "vi", "id", "ms",
                   "ja", "ko", "zh", "sw", "ca", "uz", "kk", "ka", "am"]
VOXLINGUA_LANGUAGES = ["en", "de", "fr", "es", "it", "pt", "nl", "pl", "ru", "uk", "cs", "sv", "fi", "el", "hu", "ro", "tr", "ar",
                       "fa", "iw", "hi", "bn", "ur", "ta", "th", "vi", "id", "ja", "ko", "zh", "sw", "tl", "yo", "ha", "so",
                       "ne", "si", "km", "my", "lo"]
YODAS = "espnet/yodas2"
VOXLINGUA = "https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/{}.zip"
ASVSPOOF5 = "https://zenodo.org/api/records/14498691/files/{}/content"
WAVEFAKE = "https://zenodo.org/api/records/5642694/files/generated_audio.zip/content"
LJSPEECH = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
# Subtitles that mark music, applause and the like rather than speech.
NOT_SPEECH = re.compile(r"[♪♫♬]|\[(music|applause|laughter|musique|música|musik|музыка|音楽|音乐|박수|음악)[^\]]*\]|\((music|音楽|拍手)[^)]*\)", re.I)
SHORTEST_UTTERANCE, LONGEST_UTTERANCE = 1.5, 12.0


def _clip(**kw):
    from .voice_data import Clip  # late: voice_data imports this module for its list of sources
    return Clip(**kw)


# --------------------------------------------------------------------------
# Reading over HTTP


def fetch(url: str, start: int | None = None, end: int | None = None, tries: int = 8):
    """GET with retries; with start and end only those bytes (both included)."""
    import requests
    # Raw bytes are read, so the file must come as stored: some servers gzip a .tar.bz2 again when allowed to.
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"  # end "" means to the end
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=120, stream=start is None or end == "")
            if r.status_code in (200, 206):
                return r
            error = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            error = type(e).__name__
        if attempt == tries - 1:
            raise OSError(f"{url}: {error}")
        time.sleep(min(120, 5 * 2**attempt))


class RemoteFile(io.RawIOBase):
    """A seekable file over HTTP range requests, read in blocks, so zipfile can pick out single members."""

    BLOCK = 4 << 20

    def __init__(self, url: str, size: int | None = None, get: Callable[[int, int], bytes] | None = None):
        self.url, self.pos = url, 0
        self.get = get or (lambda a, b: fetch(url, a, b).content)
        self.size = size if size is not None else int(fetch(url, 0, 0).headers["Content-Range"].rsplit("/", 1)[1])
        self.cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = self.get(i * self.BLOCK, min(self.size, (i + 1) * self.BLOCK) - 1)
        return self.cache[i]

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            block = self._block(self.pos // self.BLOCK)
            start = self.pos % self.BLOCK
            piece = block[start : start + end - self.pos]
            out += piece
            self.pos += len(piece)
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class Resuming(io.RawIOBase):
    """A download read from start to end that reconnects where it broke off. Zenodo drops long transfers."""

    def __init__(self, url: str, opener: Callable[[str, int], object] | None = None, tries: int = 30):
        self.url, self.pos, self.tries, self.response = url, 0, tries, None
        self.opener = opener or (lambda u, at: fetch(u, at, "") if at else fetch(u))
        self.started = time.time()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        for attempt in range(self.tries):
            try:
                if self.response is None:
                    self.response = self.opener(self.url, self.pos)
                n = self.response.raw.readinto(buffer)
                self.pos += n
                if self.pos and self.pos % (1 << 30) < n:
                    print(f"  {self.url.split('/')[-2]}: {self.pos / 1e9:.0f} GB, {self.pos / 1e6 / (time.time() - self.started):.0f} MB/s", flush=True)
                return n
            except Exception as error:  # urllib3 and requests raise many kinds for a dropped connection
                self.response = None
                if attempt == self.tries - 1:
                    raise
                print(f"  {self.url}: {type(error).__name__} at {self.pos / 1e6:.0f} MB, going on", flush=True)
                time.sleep(min(60, 3 * 2**attempt))

    def close(self) -> None:
        if self.response is not None:
            self.response.close()
        super().close()


def stream_tar(url: str, mode: str = "r|") -> Iterator[tuple[tarfile.TarInfo, tarfile.TarFile]]:
    """Members of a remote tar archive in order, read once and never stored."""
    with Resuming(url) as raw, tarfile.open(fileobj=io.BufferedReader(raw, 1 << 20), mode=mode) as tf:
        for member in tf:
            if member.isfile():
                yield member, tf


# --------------------------------------------------------------------------
# YODAS2


def utterances(text: dict[str, str]) -> list[tuple[float, float, str]]:
    """'<video>-<n>-<start cs>-<end cs>': 'words' -> (start s, end s, words) of plain speech of a usable length."""
    out = []
    for key, words in text.items():
        start, end = (int(v) / 100 for v in key.rsplit("-", 2)[1:])
        if SHORTEST_UTTERANCE <= end - start <= LONGEST_UTTERANCE and words.strip() and not NOT_SPEECH.search(words):
            out.append((start, end, words.strip()))
    return out


def spread(items: list, most: int, rng: np.random.Generator) -> list:
    """At most `most` items, spread over the whole list rather than bunched at its start."""
    if len(items) <= most:
        return items
    return [items[i] for i in sorted(rng.choice(len(items), most, replace=False))]


def wav_segment(data: bytes, start: float, end: float) -> bytes:
    """A piece of a PCM WAV file as a WAV file of its own."""
    import wave
    out = io.BytesIO()
    with wave.open(io.BytesIO(data)) as f, wave.open(out, "wb") as g:
        rate = f.getframerate()
        g.setparams(f.getparams())
        f.setpos(min(f.getnframes(), int(start * rate)))
        g.writeframes(f.readframes(int((end - start) * rate)))
    return out.getvalue()


def yodas(per_language: int = 1200, per_video: int = 6) -> Iterator:
    from huggingface_hub import hf_hub_download, hf_hub_url
    for lang in YODAS_LANGUAGES:
        rng, got, shard = np.random.default_rng([SEED, sum(map(ord, lang))]), 0, 0
        group = f"{lang}000"
        while got < per_language:
            name = f"data/{group}/{{}}/{shard:08d}.{{}}"
            try:
                text = json.loads(open(hf_hub_download(YODAS, name.format("text", "json"), repo_type="dataset"), encoding="utf-8").read())
            except Exception as error:  # the library raises many kinds for a missing file; no more shards
                print(f"[yodas] {lang}: {got} clips, stopped at shard {shard} ({type(error).__name__})", flush=True)
                break
            wanted = {}
            for video in text:
                picked = spread(utterances(video["text"]), per_video, rng)
                if picked:
                    wanted[video["audio_id"]] = picked
            for member, tf in stream_tar(hf_hub_url(YODAS, name.format("audio", "tar.gz"), repo_type="dataset"), "r|gz"):
                vid = member.name.rsplit("/", 1)[-1].removesuffix(".wav")
                if vid not in wanted:
                    continue
                data = tf.extractfile(member).read()
                for start, end, words in wanted[vid]:
                    yield _clip(source="yodas", media=f"yodas/{lang}/{vid}/{start:.2f}", label=0, generator="real",
                                domain=f"yodas_{lang}", group="yt:" + vid, split=hash_split("yt:" + vid, val=0.1, test=0.0),
                                data=wav_segment(data, start, end), text=words, language=lang)
                    got += 1
                if got >= per_language:
                    break
            shard += 1


# --------------------------------------------------------------------------
# VoxLingua107


def voxlingua(per_language: int = 600, per_video: int = 4) -> Iterator:
    for lang in VOXLINGUA_LANGUAGES:
        rng = np.random.default_rng([SEED, 107, sum(map(ord, lang))])
        with zipfile.ZipFile(RemoteFile(VOXLINGUA.format(lang))) as zf:
            by_video = defaultdict(list)
            for name in zf.namelist():
                if name.endswith(".wav"):
                    by_video[name.rsplit("/", 1)[-1][:11]].append(name)
            videos = list(by_video)
            rng.shuffle(videos)
            got = 0
            for vid in videos:
                for name in spread(sorted(by_video[vid]), per_video, rng):
                    yield _clip(source="voxlingua", media=f"voxlingua/{name}", label=0, generator="real", domain=f"voxlingua_{lang}",
                                group="yt:" + vid, split=hash_split("yt:" + vid, val=0.1, test=0.0), data=zf.read(name), language=lang)
                    got += 1
                if got >= per_language:
                    break


# --------------------------------------------------------------------------
# ASVspoof 5


def asvspoof_protocol(text: str) -> dict[str, tuple[str, str, int]]:
    """file -> (speaker, attack, label) from a track-1 protocol file."""
    out = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 9:
            out[p[1]] = (p[0], p[7] if p[8] == "spoof" else "real", int(p[8] == "spoof"))
    return out


ASVSPOOF5_PER_TAR = {"T": 36500, "D": 47400}


def asvspoof5(per_attack: int = 1500, val_per_attack: int = 500) -> Iterator:
    protocols = {}
    for member, tf in stream_tar(ASVSPOOF5.format("ASVspoof5_protocols.tar.gz"), "r|gz"):
        if member.name.endswith(("train.tsv", "dev.track_1.tsv")):
            protocols["T" if "train" in member.name else "D"] = asvspoof_protocol(tf.extractfile(member).read().decode())
    for part, tars, split, most in (("T", ["flac_T_aa.tar", "flac_T_ab.tar"], "train", per_attack),
                                    ("D", ["flac_D_aa.tar"], "val", val_per_attack)):
        # The archives hold the files in name order, so the first ones read hold the first names (README.txt).
        names = sorted(protocols[part])[: ASVSPOOF5_PER_TAR[part] * len(tars)]
        key = {f: protocols[part][f] for f in names}
        rng = np.random.default_rng([SEED, ord(part)])
        by_attack = defaultdict(list)
        for f, (_, attack, _) in key.items():
            by_attack[attack].append(f)
        fakes = sum(1 for a in by_attack if a != "real")
        # as many real clips as fake ones, so that both halves weigh the same
        wanted = {f for a, files in by_attack.items() for f in spread(sorted(files), most * (fakes if a == "real" else 1), rng)}
        for tar in tars:
            for member, tf in stream_tar(ASVSPOOF5.format(tar)):
                f = member.name.rsplit("/", 1)[-1].removesuffix(".flac")
                if f in wanted:
                    speaker, attack, label = key[f]
                    yield _clip(source="asvspoof5", media=f"asvspoof5/{f}", label=label, generator=attack, domain="asvspoof5",
                                group="speaker:" + speaker, split=split, data=tf.extractfile(member).read(), language="en")


# --------------------------------------------------------------------------
# WaveFake


WAVEFAKE_VAL = {"waveglow", "hifigan"}  # vocoders never trained on, to measure unknown ones


def wavefake(per_vocoder: int = 1200) -> Iterator:
    """LJSpeech sentences, real and vocoded; one sentence stays in one split. JSUT's originals are not open, so only English."""
    rng = np.random.default_rng([SEED, 31])
    with zipfile.ZipFile(RemoteFile(WAVEFAKE)) as zf:
        by_vocoder = defaultdict(list)
        for name in zf.namelist():
            folder = name.split("/")[-2] if name.count("/") else ""
            if name.endswith(".wav") and folder.startswith("ljspeech_"):
                by_vocoder[folder.removeprefix("ljspeech_")].append(name)
        sentences = set()
        for vocoder, names in sorted(by_vocoder.items()):
            for name in spread(sorted(names), per_vocoder, rng):
                sentence = re.sub(r"(_gen|_generated)?\.wav$", "", name.rsplit("/", 1)[-1])
                sentences.add(sentence)
                split = "val" if vocoder.lower().replace("_", "") in WAVEFAKE_VAL else hash_split("lj:" + sentence, val=0.1, test=0.0)
                yield _clip(source="wavefake", media=f"wavefake/{vocoder}/{sentence}", label=1, generator=vocoder, domain="wavefake",
                            group="lj:" + sentence, split=split, data=zf.read(name), language="en")
    for member, tf in stream_tar(LJSPEECH, "r|bz2"):
        sentence = member.name.rsplit("/", 1)[-1].removesuffix(".wav")
        if member.name.endswith(".wav") and sentence in sentences:
            yield _clip(source="wavefake", media=f"wavefake/real/{sentence}", label=0, generator="real", domain="wavefake",
                        group="lj:" + sentence, split=hash_split("lj:" + sentence, val=0.1, test=0.0), data=tf.extractfile(member).read(),
                        language="en")


SOURCES = {"yodas": yodas, "voxlingua": voxlingua, "asvspoof5": asvspoof5, "wavefake": wavefake}
