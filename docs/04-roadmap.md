# Roadmap and status

A module is **done** when its test passes and its numbers, if it has any, are in
`reports/`. Order: evidence that needs no training first, then the experts, then
the products built on them.

| # | Module | Status | Proof |
|---|---|---|---|
| M1 | Provenance: C2PA, metadata, AI labels | in progress | `metadata.test.mjs` |
| M2 | Open watermarks | in progress | `watermark.test.mjs` |
| M8 | Verdict rules | in progress | `verdict.test.mjs` |
| M6 | Face expert | data downloading | `reports/face/` |
| M4 | AI-picture expert | first check run | `reports/synthetic/` |
| M5 | Motion expert | planned | `reports/motion/` |
| M11 | Examine dashboard | planned | end-to-end test |
| M3 | SynthID hand-off and record | planned | end-to-end test |
| M10 | Localisation | planned | visual check |
| M9 | Stress test | planned | end-to-end test |
| M14 | Case file | planned | end-to-end test |
| M13 | Batch triage | planned | end-to-end test |
| M12 | Live check | planned | end-to-end test with a fake camera |
| M15 | Accuracy page | planned | reads `reports/` |
| M7 | Voice expert | planned, after the above | `reports/voice/` |

## Later

- Browser extension: right-click any picture or video on a page.
- Public HTTP API with a queue, for platforms. Needs a GPU host, not Vercel.
- Google Verify AI as an optional check, once a project is on its allow-list.
- Retraining every quarter on new generators; detectors age.
- FaceForensics++, Celeb-DF and Deepfake-Eval-2024 results, once access is
  granted to the project owner. Each needs a request in their name.
