# Voice expert, second version: our own model on rich open data

Decided on 17 December 2026. The first voice model (`voice1`) started from somebody else's finished detector whose training
data is not published, and it raised too many false alarms on genuine speech from unfamiliar sources (English 56 % passed).
The second version is built differently:

- **Our own model.** It starts from XLS-R 300M as Meta published it (self-supervised on real speech, never trained on fakes)
  and is trained only by us. No third-party detector weights.
- **Rich open data.** Every open dataset whose licence and access allow it, real and fake, in as many languages and
  recording conditions as possible.
- **Our own fakes on top.** Genuine recordings go through vocoders, speech codecs and voice-cloning TTS that we run
  ourselves, so every fake has a genuine twin with the same speaker and words. Then the only thing left to learn is how it
  was made. Ideas from Wang and Yamagishi ([arXiv 2210.10570](https://arxiv.org/abs/2210.10570),
  [2309.06014](https://arxiv.org/abs/2309.06014): vocoded copies as training fakes) and CodecFake
  ([2406.08112](https://arxiv.org/abs/2406.08112), [2501.08238](https://arxiv.org/abs/2501.08238): codec resynthesis
  generalises better than vocoders alone).
- **Honest tests.** Whole datasets and whole generator families are kept out of training, chosen before training starts.

## Sources

| Source | What | Licence, access | Role |
| --- | --- | --- | --- |
| [YODAS2](https://huggingface.co/datasets/espnet/yodas2) | Real speech from Creative Commons YouTube videos, 149 languages, with transcripts | CC BY, open | real, training and validation; source for our own fakes |
| [VoxLingua107](https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/) | Real speech, 107 languages, YouTube | CC BY 4.0, open | real, more languages and channels |
| [ASVspoof 5](https://zenodo.org/records/14498691) | About 2,000 speakers, 32 attack methods, codecs and channels, English | ODC-By 1.0, open (142 GB) | real and fake, training; some attacks held out |
| [WaveFake](https://zenodo.org/records/5642694) | Vocoder fakes of LJSpeech and JSUT, English and Japanese | CC BY-SA 4.0, open | fake, training |
| [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild) | Public figures, real and faked, from online videos | CC BY-SA 4.0, open | **test only** |
| [MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny) | 64 English and 15 German synthesisers, with M-AILABS originals | CC BY-NC 4.0, open | **test only** |
| [Commercial-Voices-2026-mini](https://huggingface.co/datasets/wasitaigeneratedcom/commercial-voices-2026-mini) | 14 paid voice services of 2026, 20 languages | open | **test only**. Its genuine clips come from VoxPopuli, LibriTTS, MLS and FLEURS, so none of these four corpora is used anywhere else |
| [garystafford/deepfake-audio-detection](https://huggingface.co/datasets/garystafford/deepfake-audio-detection) | Six paid services | CC BY 4.0, open | test only |

Gated sets (full MLAAD, Emilia, Deepfake-Eval-2024, SpoofCeleb, Common Voice) need an access request in the owner's own
name. They can be added later; nothing here depends on them.

## Our own fakes

Each family is a different way speech is made today. The split between training and validation is by family, so validation
always measures a kind of generator the model has not seen.

| Family | Generators (open licences) | Train | Validation |
| --- | --- | --- | --- |
| Vocoder copy | Vocos (MIT), BigVGAN v2 (MIT), HiFi-GAN | Vocos, HiFi-GAN | BigVGAN |
| Codec copy | EnCodec, DAC (MIT), SNAC (MIT), Mimi (CC BY) | EnCodec, DAC, SNAC | Mimi |
| Voice cloning TTS | Chatterbox multilingual (MIT, 23 languages), Kokoro (Apache), CosyVoice 2 (Apache) | Chatterbox, Kokoro | CosyVoice |

Real and fake stay balanced within every source and language, so that neither can give the answer.

## Measurements, decided now

- Validation (for every choice): held-out families above, held-out ASVspoof 5 attacks, held-out speakers.
- Test (read once, at the end): In-the-Wild, MLAAD-tiny, Commercial-Voices-2026-mini, garystafford.
- Reported for each: AUC, fakes caught and genuine passed at the shipped threshold, per language and per generator, and after
  MP3, messenger, telephone, noise and echo.
- The threshold is set on genuine validation speech of every source, for at most 5 % false alarms.

## Order of work

1. `voice_sources.py`: YODAS2 and VoxLingua107 per language, ASVspoof 5, WaveFake; the same cleaning as now.
2. `voice_factory.py`: vocoder and codec copies of the genuine clips (runs on the Kaggle GPU).
3. Voice-cloning TTS in the factory.
4. `voice2` trained from `base`; compare with `voice1` on validation; test once; export at 4 bit.
