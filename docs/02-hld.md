# High-level design

## Principles

1. **Evidence, not an oracle.** Every check reports what it found, what that is
   worth, and what it cannot tell. The verdict names the checks that decided it.
2. **Proof outranks statistics.** A valid signature or an embedded watermark
   beats any neural network.
3. **"Nothing found" never means "real".** The interface says so in words.
4. **Media stays on the device.** Analysis runs in the browser. There is no
   upload, so there is no server to breach, no video size limit and no GPU bill.
5. **One pipeline, two languages.** Python trains and measures, JavaScript
   ships. Shared tests prove that both see the same pixels.

## System

```mermaid
flowchart LR
  subgraph Browser
    direction LR
    IN[File, batch or live call] --> FR[Frames and bytes]
    FR --> P[Provenance<br/>C2PA, metadata, labels]
    FR --> W[Open watermarks]
    FR --> F[Face expert]
    FR --> S[AI-picture expert]
    S --> M[Motion expert]
    IN -. by hand .-> G[Google SynthID Detector]
    P --> V{Verdict rules}
    W --> V
    G -. recorded .-> V
    F --> V
    M --> V
    S --> V
    V --> UI[Dashboard]
    UI --> R[Case file]
  end
  subgraph Training machine
    D[Open datasets] --> X[Extract, split, dedupe] --> T[Train] --> E[Evaluate] --> O[ONNX models]
    E --> Q[reports/metrics.json]
  end
  O -->|static files| Browser
  Q -->|shown on the Accuracy page| Browser
```

## Modules

| # | Module | Question it answers | Basis of the answer |
|---|---|---|---|
| M1 | Provenance | What does the file say, and who signed it? | Cryptography; metadata is only a claim |
| M2 | Open watermarks | Did a Stable Diffusion, SDXL or FLUX script mark it? | Embedded bits, with a chance level |
| M3 | SynthID | Is Google's watermark in it? | Official detector, run by the user |
| M4 | AI-picture expert | Does the whole picture look generated? | Calibrated model |
| M5 | Motion expert | Do the frames fit together like a camera recording? | Calibrated model |
| M6 | Face expert | Was a face swapped, re-enacted or animated? | Calibrated model |
| M7 | Voice expert | Is the speech cloned? | Calibrated model |
| M8 | Verdict | What follows from all of this? | Fixed, documented rules |
| M9 | Stress test | Does the answer survive recompression and resizing? | The same models on damaged copies |
| M10 | Localisation | Which part of the picture drove the score? | Patch-level scores |
| M11 | Examine | One file in depth | |
| M12 | Live check | Is the person in this call real? | Screen share, sampled in real time |
| M13 | Batch triage | Which of these files need a human? | |
| M14 | Case file | What can I attach to a report? | SHA-256, versions, all findings |
| M15 | Accuracy | How often is this wrong? | `reports/`, never marketing copy |

## How findings become a verdict

```mermaid
flowchart TD
  A[All findings] --> B{Trusted signature,<br/>embedded watermark or<br/>recorded SynthID hit says AI?}
  B -- yes --> P[AI-generated / edited with AI<br/>proven]
  B -- no --> C{Generator settings or<br/>AI label in metadata?}
  C -- yes --> L[Likely AI-generated]
  C -- no --> D{Highest calibrated probability}
  D -- 90 % or more --> L2[Likely]
  D -- 65 to 90 % --> L3[Possibly]
  D -- 35 to 65 % --> U[Inconclusive]
  D -- below 35 % --> N[No signs of AI found<br/>not proof of authenticity]
```

The models are combined by taking the highest probability, not the average: a
swapped face sits in an otherwise genuine video, and averaging would hide it.

## Deployment

A static site on Vercel. Vercel functions cannot hold PyTorch and reject request
bodies above a few megabytes, which rules out uploading video; running in the
browser avoids both limits and is better for privacy.

- Models are static files, downloaded once and cached.
- Cross-origin isolation headers allow multi-threaded WebAssembly.
- No analytics, no third-party scripts, fonts served from the same origin.

## Not in scope

- Identifying people. The face expert compares nobody with anybody.
- Claiming that a file is authentic, unless a trusted camera signed it.
- Text detection.
