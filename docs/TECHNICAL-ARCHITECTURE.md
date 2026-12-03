# ESHARA technical architecture

## Overview

ESHARA is a static browser application designed to be deployable on GitHub Pages. It has no project backend and does not require a paid API key. The main runtime is the browser.

```text
Camera stream
    │
    ▼
MediaPipe Hand Landmarker (pretrained vision model)
    │  up to 2 hands × 21 landmarks × (wrist xyz + normalized xyz)
    ▼
12-frame temporal window
    │
    ├── sample recorder ──► language-specific local dataset (IndexedDB for optional videos; localStorage for landmark sequences)
    │
    ▼
K-Nearest Neighbors (KNN)
    │  average per-frame RMS distance + majority/weighted vote
    ▼
smoothed label ──► Arabic phrase builder ──► Web Speech API
```

## Feature representation

For each detected hand, the application stores three normalized wrist coordinates and 21 × 3 relative landmark values. Two hand slots are used, giving 132 numbers per frame. A training example contains 12 consecutive sampled frames.

The wrist coordinates preserve some translation information; relative coordinates describe hand shape and articulation. The model compares sequences in their recorded time order. It is a compact educational baseline, not a production sign-language understanding model.

## Recognition

1. Collect at least three samples for each label (more varied samples are strongly recommended).
2. Split a small part of each class into an internal hold-out test set.
3. Calculate sequence distance between the current window and the stored examples.
4. Select the nearest K=3 examples and vote by inverse distance.
5. Apply a distance threshold and a short temporal voting window to reduce unstable labels.

The UI calls the result a **similarity indicator**, not a calibrated probability. Because the dataset is user-provided and may be small, the hold-out score should not be treated as an estimate of performance in the wider community.

## Language packs

Each pack stores its own `labels`, `sources`, and `samples`. The pack identifier is stored with the application dataset. This prevents accidental mixing of examples from different signed languages. A pack can be added in the app, but adding a pack does not create a dictionary: its vocabulary, example videos, linguistic metadata and sign labels must be collected and reviewed separately.

## Privacy

- Video frames are read in the browser and are not sent to an ESHARA server.
- Landmark sequences and labels are stored in browser localStorage.
- User-added sign-demo videos are stored in browser IndexedDB.
- MediaPipe's own privacy notice says the inputs are processed on device; it may send API usage/performance metrics. Review the notice before a public deployment.
- The GitHub Pages deployment publishes only the static source code, not the browser's local dataset.

## Offline behavior

The service worker caches the first-party app shell (HTML, CSS, JavaScript, manifest, icons). It intentionally does not cache MediaPipe's WASM bundle or the model file in this starter, so the vision pipeline needs an internet connection on first use and may not work offline unless the browser has retained those resources independently.
