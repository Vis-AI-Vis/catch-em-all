# Proposal

## Why

The explanations so far use one block of the model (block 10) and one layer for neighbours, but viewers cannot see *why* block 10, what the 12 blocks do, or *where* in the model a real animal turns into a Pokémon — the "which layer" question from the project goal (README). A probe on gallery images showed this is answerable cheaply: all 12 per-block Grad-CAM maps come from one backward pass (≈ 0.1 s), and the nearest Pokémon per layer shows when the answer forms (bison → Bouffalant from layer 8, antelope → Sawsbuck from layer 10, a koala never settles).

Additionally, user feedback on the dashboard: the top guesses should show a picture of the Pokémon the model guessed, so viewers can judge at a glance whether the guess "makes sense".

## What Changes

- **"Inside the model" view** (4th dashboard tab and a notebook section) for the current image:
  1. **Model diagram** with plain-language descriptions: image → 196 patches → blocks 1–12 → summary (CLS) → 1,025 Pokémon; what early, middle and late blocks typically do (stated as the usual picture for image models, not a rule).
  2. **Grad-CAM for every block** — a strip of 12 heatmaps for the selected Pokémon.
  3. **Evidence for block 10:** agreement between each block's Grad-CAM and occlusion, for the current image *and* as the median over the gallery (precomputed reference); and the measured strength of background "outlier tokens" per block (max / median patch-token norm), which explains noisy maps in some blocks.
  4. **"When does it become <Pokémon>?"** — the nearest Pokémon image at each of the 12 layers, highlighting the layer from which the answer stays the final prediction.
  - A visible caveat: block 10 is where *our explanations* agree best with occlusion; this does not prove the decision is made there (item 4 shows where the answer forms).
- **Picture of the top guess:** one image (any) of the top-guessed Pokémon from the dataset next to the guesses, or a "no image in the dataset" note (e.g. Wyrdeer).
- Reusable computation in `src/` (per-block Grad-CAM in one pass, token-norm profile, per-layer nearest Pokémon); the gallery-median reference is computed once and added to the dashboard bundle (small JSON).

**Out of scope:** fine-tuning a comparison model (model B), the base-ViT comparison, linear probes, attention-head visualisations, the AM-2k gallery refocus.

## Capabilities

### New Capabilities

- `layer-analysis`: per-block and per-layer analysis of one image — Grad-CAM for every block, agreement with occlusion per block, outlier-token profile, nearest Pokémon per layer and the layer from which the prediction is stable.

### Modified Capabilities

- `explanation-dashboard`: the "Top guesses" requirement changes (image of the top-guessed Pokémon); a new "Inside the model" view requirement is added.

## Impact

- New module in `src/` for layer analysis; plots in `src/visualisation.py`; new section in `phase2_analysis_AI.ipynb`.
- `dashboard.py`: new tab; top-guesses panel with images.
- `assets/dashboard/`: new `layer_reference.json` (gallery medians, a few KB) written by the export script — no change to the large embeddings file.
- Memory/speed: probe peak ≈ 1.5 GB (unchanged), ≈ 0.1 s extra for the 12 maps; occlusion result is reused from the existing panel.
- Docs: `docs/dashboard.md`, `CLAUDE.md`, `docs/ai-interaction-log.md`.
