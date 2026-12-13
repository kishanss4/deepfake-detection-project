# What we can learn from reverse-SynthID

Read on 12 December 2026: <https://github.com/aloshdenny/reverse-SynthID> (README, issue titles, file list) and the C port
<https://github.com/hackerfactor/reverse-SynthID-C> (README). Nothing was run and nothing was copied. The test below was
done on 13 December with an unexpected outcome: see [01-research.md](../01-research.md), section 5.

## What it claims

- SynthID adds nearly the same faint pattern to every picture of one Gemini model. Its phase is the same from picture to
  picture; the green channel carries most of it.
- The pattern sits at different frequencies for each picture size, so a template only fits the size it was made from.
- A detector built on this is said to be 90 % accurate. We found no false-alarm rate next to that number.

## Why we do not simply use it

- Users report that the detector fails on the project's own validation pictures (issue 49), on Gemini 2.5 and Gemini 3 Pro
  (43) and after model changes (52), and that a channel mix-up causes false alarms (48). These are reports, not checked by us.
- Issue 45: the project's detector gave good results on its cleaned pictures while Gemini still found the mark. The two do not
  measure the same thing.
- The licence field on GitHub is "Other" and the READMEs say research and educational use only. The licence text is still
  unread. No code or codebook goes into this repository.
- Much of the project removes the watermark. Underlight detects; that part is not used.
- Its older codebooks are pickle files, which can run code when opened. Do not load them.

## What we take: the idea

Average the phase of the noise residual over many pictures of one generator, then check whether a new picture agrees with it.

Planned test, with our own code and our own template:

1. Pictures: `data/raw/aiimage/nano_banana2/fake` (245) and `edit_nano_banana2/fake` (250). They should carry SynthID, but that
   is an assumption: confirm a few by hand at <https://synthid.com/>.
2. Build the template from one half, score the other half. Keep edits of the same source in the same half.
3. Compare with other generators and real photos at the same size and JPEG quality. Otherwise the test measures picture size or
   the 8 x 8 JPEG grid. Build a template for another generator too: if that one "works" as well, it is not SynthID.
4. Report detection rate at a false-alarm rate near zero, and again after JPEG and resizing.

If it passes, it becomes an experimental hint, worded "pattern similar to SynthID", never proof. If it fails, the numbers go into
[01-research.md](../01-research.md) and the hand-off to Google's own checker stays the only SynthID route.
