# Proposal

## Why

Phase I showed *that* the Pokémon classifier confidently mistakes some real animals for specific Pokémon (e.g. cattle → Bouffalant, antelope → Sawsbuck), and that cartoonizing removes some mistakes (cattle) but not others (antelope). It cannot show *why*. Phase II needs per-image explanations of **where** the model looks and **what** it considers the image similar to, as the first building blocks of an explorable explanation ("upload an animal, see why it became Pokémon X").

## What Changes

- **Where — saliency maps** for a chosen image and a chosen Pokémon class (top-1 or any top-k candidate):
  - **Grad-CAM** adapted to the Vision Transformer (class-specific heatmap).
  - **Patch occlusion**: hide image regions and measure the drop in the class probability (model-agnostic, intuitive; also serves as a check of Grad-CAM).
- **What — example-based explanations:**
  - **Nearest Pokémon neighbours**: the Pokémon dataset images closest to the input in the model's internal representation.
  - **"This looks like that"**: for an important region of the input (from the saliency map), the most similar regions in Pokémon images.
- An **explanation view** in the notebook combining both for one image (image, top-k prediction, heatmaps, neighbours, patch matches) — a static precursor of a later dashboard.
- Applied to the representative gallery to compare mistakes, style triplets, uncertain animals and Pokémon controls (e.g. testing whether the cattle → Bouffalant mistake relies on texture and antelope → Sawsbuck on shape).
- All computation is separated from plotting, so a later dashboard can reuse it.

**Out of scope:** the dashboard itself, layer-wise analysis (probes, base-model comparison), fine-tuning additional models.

## Capabilities

### New Capabilities

- `saliency-explanations`: class-specific maps of which image regions drive a prediction (Grad-CAM, patch occlusion).
- `example-based-explanations`: explaining a prediction through similar Pokémon images and image regions (nearest neighbours, "this looks like that").

### Modified Capabilities

<!-- none -->

## Impact

- New modules in `src/` for saliency and example-based explanations; new sections in `phase2_analysis_AI.ipynb`.
- New cached files under `predictions/` (image representations of the Pokémon dataset).
- Depends on change `add-representative-gallery` (default input images).
- No new dependencies expected (PyTorch hooks instead of an explainability library); any added library goes into `requirements.txt`.
