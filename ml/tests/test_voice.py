"""The voice network against the transformers library, and the audio handling on made-up sounds."""
import numpy as np
import pytest
import torch

from deepfake_detector import voice
from deepfake_detector.voice_data import codec, damage, decode, narrow, speech_only

START = voice.FOLDER / "tropa_small.safetensors"


@pytest.mark.skipif(not START.exists(), reason="starting weights not downloaded")
def test_same_numbers_as_transformers():
    transformers = pytest.importorskip("transformers")
    depth = 2
    cfg = transformers.Wav2Vec2Config(
        hidden_size=1024, num_hidden_layers=depth + 1, num_attention_heads=16, intermediate_size=4096, feat_extract_norm="layer",
        conv_bias=True, do_stable_layer_norm=True, num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16)
    theirs = transformers.Wav2Vec2Model(cfg).eval()
    names = {k for k in theirs.state_dict() if k != "masked_spec_embed"}
    raw = voice._read_safetensors(START, {"ssl." + k for k in names})
    theirs.load_state_dict({k.removeprefix("ssl."): v for k, v in raw.items()}, strict=False)
    ours = voice.load_start(depth, "tuned", START).eval()
    wave = torch.from_numpy(np.random.default_rng(0).normal(0, 0.1, (2, 32000)).astype(np.float32))
    with torch.inference_mode():
        normal = (wave - wave.mean(1, keepdim=True)) / (wave.std(1, keepdim=True) + 1e-7)
        want, got = theirs(normal, output_hidden_states=True).hidden_states, ours(wave)
    assert len(got) == depth + 1
    for a, b in zip(want, got):
        assert torch.allclose(a, b, atol=2e-3 * float(a.abs().max()))


def test_windows():
    assert voice.windows(np.ones(1000, np.float32)).shape == (1, voice.WINDOW)
    assert len(voice.windows(np.zeros(voice.WINDOW))) == 1
    w = voice.windows(np.arange(10 * voice.RATE), most=3)
    assert len(w) == 3 and w[0][0] == 0 and w[-1][-1] == 10 * voice.RATE - 1
    assert len(voice.windows(np.zeros(600 * voice.RATE))) == 12


def tone(seconds=2.0, hz=440):
    return (0.5 * np.sin(2 * np.pi * hz * np.arange(int(seconds * voice.RATE)) / voice.RATE)).astype(np.float32)


@pytest.mark.parametrize("name,kbit", [("mp3", 32), ("opus", 16), ("aac", 32)])
def test_codec_keeps_length_and_sound(name, kbit):
    x = tone()
    y = codec(x, name, kbit)
    assert len(y) == len(x)
    peak = np.abs(np.fft.rfft(y[8000:24000])).argmax()
    assert abs(peak - 440) <= 2 and 0.2 < np.abs(y).max() < 1.0


def test_narrow_and_damage():
    assert np.abs(narrow(tone(hz=6000), 3400)).max() < 0.01
    for seed in range(25):
        y = damage(tone(4), np.random.default_rng(seed))
        assert y.shape == (4 * voice.RATE,) and np.isfinite(y).all() and np.abs(y).max() > 0.01


def test_silence_is_cut():
    speech = np.array([0.0] * 50 + [0.9] * 40 + [0.1] * 60 + [0.9] * 20 + [0.0] * 50)
    wave = np.ones(len(speech) * 512, np.float32)
    kept = len(speech_only(wave, speech)) / 512
    assert 60 + 4 * 4 <= kept <= 60 + 4 * 6
    assert len(speech_only(wave, np.zeros(220))) == 0
