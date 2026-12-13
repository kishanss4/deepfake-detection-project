# Research: what a deepfake detector has to do in 2026

Compiled 12 December 2026. Law-firm summaries, vendor reports and preprints are
marked as such. Check the primary text before relying on a legal deadline.

## 1. What changed since this project began

The first version asked one question: *was the face in this video swapped?*
That was the right question in 2019. Today:

- Whole pictures and videos are synthetic, with no original to swap into.
- Real photos are edited locally: one object, one face, one sign.
- Attacks are live. The tool sits inside a video call, not in an uploaded file.
- Files increasingly *say* where they come from, through signed credentials,
  watermarks and mandatory labels.

So the question is now: *what can be established about the origin of this media,
and how sure are we?*

## 2. Who needs it

| User | Situation | What they need from us |
|---|---|---|
| Someone called by "their boss" or "their bank" | A live video call that feels off | An answer during the call, without installing anything |
| Victim of a fake image or video | Must report it to a platform quickly | A case file to attach to the report |
| Journalist, fact-checker | A clip is spreading, the source is unclear | Every piece of evidence, and what it does *not* prove |
| Trust and safety, marketplace, insurer | Hundreds of files a day | Batch triage, sorted by risk, exportable |
| Lawyer, investigator | The file may be disputed later | File hash, model versions, a repeatable result |
| Teacher, student | Wants to understand, not only to be told | Visible reasoning and honest error rates |

Scale, with the caveat that most figures come from companies selling detection:

- 62 % of organisations reported a deepfake incident; 41 % were hit on audio
  calls, 35 % on video (Gartner, n = 302, [cited by Keepnet](https://keepnetlabs.com/blog/deepfake-statistics-and-trends.md)).
- Only 7 % of 713 anti-fraud professionals rate their organisation more than
  moderately prepared ([ACFE and SAS, March 2026](https://www.sas.com/en_us/news/press-releases/2026/march/acfe-anti-fraud-technology-study-deepfakes.html)).
- Attackers swap a face, feed it in as a virtual camera, and hide the device
  ([WEF, 2026](https://reports.weforum.org/docs/WEF_Unmasking_Cybercrime_Strengthening_Digital_Identity_Verification_against_Deepfakes_2026.pdf)).

## 3. What the law now asks for

**European Union.** The transparency rules for AI-generated content, Article 50
of the AI Act, have applied [since 2 August 2026](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content).
Providers must mark and make detectable what their systems generate; deployers
must label deepfakes. A voluntary code of practice was
[confirmed as adequate](https://www.faegredrinker.com/zh/insights/publications/2026/7/eu-ai-act-commission-confirms-transparency-code-of-practice-as-adequate-and-publishes-final-version-of-its-guidelines-on-transparency-obligations)
for showing compliance.

**India.** The IT Rules amendment in force [since 20 February 2026](https://www.onmanorama.com/news/india/2026/02/10/india-tightens-rules-on-ai-generated-content-mandates-removal-of-offensive-posts-within-3-hours.amp.html)
defines "synthetically generated information", requires labels, and
[cuts the takedown window from 36 to 3 hours](https://theprint.in/india/governance/36-hr-takedown-window-cut-to-3-hrs-centre-notifies-it-rules-amendment-to-tighten-noose-on-deepfakes/2851104)
after a government or court order.

**United States courts.** Proposed Federal Rules of Evidence 707 (machine
output must meet expert-reliability standards) and 901(c) (how to challenge a
suspected fabrication) are [drafts, not adopted](https://www.uscourts.gov/sites/default/files/document/2026-10-evidence-rules-agenda-book.pdf).
The direction is clear all the same: a score without a documented method will
not carry weight.

*Consequences for the design:* read every label and credential the rules are
producing; make the output a case file with hashes and versions; be fast.

## 4. Why detectors fail

[Deepfake-Eval-2024](https://arxiv.org/abs/2503.02857) collected deepfakes that
really circulated. Open-source detectors lost about 50 % of their AUC on video,
48 % on audio and 45 % on images compared with their own papers. The authors
suspect the models had learnt quirks of the academic datasets. The usual causes,
and what this project does about each:

| Cause | Counter-measure here |
|---|---|
| The same people in training and test | Splits by person, video and prompt; near-duplicate search on top |
| Real and fake come from different sources | 50/50 balance *within* each source, so origin predicts nothing |
| Codec and sharpness give the label away | Identical random degradation of both classes; audit with the face hidden |
| Only known generators are tested | Whole generators held out, reported separately as "unseen" |
| Pristine test files | The same test after JPEG, blur, noise and downscaling |
| A forced yes/no answer | Calibrated probability and an explicit "inconclusive" band |

## 5. SynthID: what is and is not possible

SynthID is Google DeepMind's invisible watermark. Partners now include
[OpenAI, NVIDIA and Kakao](https://deepmind.google/models/synthid/).

- **Anyone can check a file by hand** at Google's [SynthID Detector](https://synthid.com/)
  (image, video, audio), which since [10 December 2026](https://blog.google/innovation-and-ai/technology/ai/new-updates-to-synthid-detector/)
  also reads C2PA credentials.
- **OpenAI has its own checker**, [openai.com/verify](https://openai.com/verify), since it
  [adopted SynthID](https://openai.com/index/advancing-content-provenance) (announced 19 May 2026). It reads only OpenAI's
  mark. Its [Content Provenance API](https://help.openai.com/en/articles/8912793) is free within limits, but excludes general
  business use and needs a key, which a static site cannot keep secret.
- **There is no public API or published decoder for the pixel watermark.**
  Google Cloud's new [Verify AI API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/ai-content-detection)
  is allow-list only, handles images only, and its documentation lists a
  likelihood level and C2PA results. It does not mention SynthID.

A button here that claimed to "detect SynthID" locally would be made up. What the
app does instead: tell the user when a file's signed credentials name a company that
uses SynthID, send them to the official detector, and record the result in the
case file as a check the user performed.

### A fixed pattern in GPT Image 2 pictures (own measurement, 13 December 2026)

Inspired by the claim of [reverse-SynthID](https://github.com/aloshdenny/reverse-SynthID) that the mark has the same phase in
every picture; no code or data of that project was used. Scripts: `ml/studies/`. Data: DailyBench, 1024 x 1024 pictures.

| | Result |
|---|---|
| GPT Image 2 pictures found (520, each scored by a template that never saw its source) | 93.8 % |
| the same after JPEG quality 30 / shrinking to 720 px / to 384 px | 92.1 % / 92.3 % / 81.9 % |
| False alarms on 1,762 real photos | 0, highest 3.2 with the limit at 5 |
| False alarms on 1,512 pictures of eight other sets of generated pictures | 0, highest 3.3 |
| After moving the picture by 8 px, or cutting off a 5 % border | 0 % |
| Nano Banana 2, where the claim came from | 2 % found at 0.5 % false alarms: not usable |

(Brightness only, 30,000 frequencies, 60 to 280 cycles per picture.) What this does not show:

- **Whether the pattern is SynthID.** OpenAI says its pictures carry it, and the pattern looks like noise rather than a grid.
  A habit of the generator would look similar. Checking some of these pictures at openai.com/verify would help to tell.
- That it holds outside DailyBench: one source, one size. The real photos were 512 px and had to be enlarged.
- Anything about a picture in which it is not found.

Next: search for the position, so that cropping is tolerated; test fresh pictures from ChatGPT; then a reader in the app, named
"pattern of GPT Image 2", not "SynthID".

What *can* be decoded locally is the open watermark that the Stable Diffusion,
SDXL and FLUX reference code embeds. We do that.

## 6. Building blocks chosen

| Need | Choice | Why |
|---|---|---|
| Face-manipulation data | TalkingHeadBench (MIT), CelebV-HQ clips (CC BY 4.0), DeepFakeFace (OpenRAIL), DeepGuard (MIT) | Openly published. FaceForensics++, Celeb-DF and DFDC need a signed request; unofficial re-uploads are not used |
| AI-image expert | [ViT-S/16 fine-tuned on 131 synthetic sources](https://huggingface.co/Thermostatic/community-forensics-low-quality-detector-2026-08) (MIT), from [Community Forensics](https://arxiv.org/abs/2411.04125) | Far more generators than a 4 GB laptop GPU could learn from scratch |
| AI-image test | [DailyBench](https://arxiv.org/abs/2607.24016) (Apache 2.0) | GPT-Image 2, Nano Banana 2, FLUX.2, paired with real photos |
| AI-video data | [AIGVDBench](https://arxiv.org/abs/2601.11035) (CC BY 4.0) | Real clips and 29 video generators that share prompts |
| Signed provenance | C2PA SDK of the Content Authenticity Initiative (MIT) with the official trust list | The reference implementation |
| Face-swap cues that transfer | [Self-blended images](https://arxiv.org/abs/2204.08376) | Teaches the blending step, not one generator's fingerprint |
