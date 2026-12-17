"""The open speech sources, without the network: range reading, transcripts, protocol files."""
import io
import wave
import zipfile

import numpy as np

from deepfake_detector import voice_sources as vs


def test_remote_file_reads_a_zip_through_ranges():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(30):
            zf.writestr(f"x/{i}.wav", bytes([i]) * (5000 + i))
    data, asked = buf.getvalue(), []

    def get(a, b):
        asked.append((a, b))
        return data[a : b + 1]

    vs.RemoteFile.BLOCK = 4096  # small blocks, so that members cross them
    try:
        with zipfile.ZipFile(vs.RemoteFile("mem://", len(data), get)) as zf:
            assert zf.read("x/17.wav") == bytes([17]) * 5017
            assert len(zf.namelist()) == 30
    finally:
        vs.RemoteFile.BLOCK = 4 << 20
    assert all(b - a < 4096 for a, b in asked) and len(asked) < len(data) // 4096 + 2


def test_utterances_keep_plain_speech_of_usable_length():
    text = {"vid-00000-00000000-00000120": "too short",
            "vid-00001-00000200-00000700": "hello there",
            "vid-00002-00000700-00001400": "♪ la la la ♪",
            "vid-00003-00001400-00002000": "[Music]",
            "vid-00004-00002000-00004000": "far too long " * 3,
            "vid-00005-00004000-00004600": "  "}
    assert vs.utterances(text) == [(2.0, 7.0, "hello there")]


def test_spread_takes_from_everywhere():
    rng = np.random.default_rng(0)
    picked = vs.spread(list(range(1000)), 10, rng)
    assert len(picked) == 10 and picked == sorted(picked) and picked[-1] > 500
    assert vs.spread([1, 2], 10, rng) == [1, 2]


def test_wav_segment():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes(np.arange(48000, dtype=np.int16).tobytes())
    with wave.open(io.BytesIO(vs.wav_segment(buf.getvalue(), 0.5, 1.0))) as w:
        assert w.getframerate() == 24000 and w.getnframes() == 12000
        assert np.frombuffer(w.readframes(1), np.int16)[0] == 12000


def test_asvspoof_protocol():
    text = "S1 T_0001 F - - - AC1 A03 spoof -\nS2 T_0002 M - - - AC0 - bonafide -\nbroken line\n"
    assert vs.asvspoof_protocol(text) == {"T_0001": ("S1", "A03", 1), "T_0002": ("S2", "real", 0)}


def test_a_broken_download_goes_on_where_it_stopped():
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i in range(40):
            info = tarfile.TarInfo(f"flac_T/T_{i:04d}.flac")
            info.size = 3000 + i
            tf.addfile(info, io.BytesIO(bytes([i]) * info.size))
    data, opened = buf.getvalue(), []

    class Response:
        def __init__(self, at):
            self.at, self.left = at, 20000  # every connection breaks after 20 kB
            self.raw = self

        def readinto(self, b):
            if self.left <= 0:
                raise ConnectionError("dropped")
            piece = data[self.at : self.at + min(len(b), self.left, 7000)]
            b[: len(piece)] = piece
            self.at += len(piece)
            self.left -= len(piece)
            return len(piece)

        def close(self):
            pass

    def opener(url, at):
        opened.append(at)
        return Response(at)

    vs.time.sleep, sleep = (lambda s: None), vs.time.sleep
    try:
        raw = vs.Resuming("mem://x", opener)
        with tarfile.open(fileobj=io.BufferedReader(raw, 1 << 16), mode="r|") as tf:
            got = {m.name: tf.extractfile(m).read() for m in tf if m.isfile()}
    finally:
        vs.time.sleep = sleep
    assert len(got) == 40 and got["flac_T/T_0017.flac"] == bytes([17]) * 3017
    assert len(opened) > 5 and opened == sorted(opened)
