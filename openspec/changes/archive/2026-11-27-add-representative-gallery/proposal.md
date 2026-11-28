# Proposal

## Why

Phase II explanation methods (Grad-CAM, occlusion, nearest neighbours, and later layer analysis and a dashboard) need a small, fixed set of example images to be run on, compared and discussed. Phase I produced predictions for ~11,400 images; picking examples ad hoc per notebook would make results hard to compare and impossible for teammates to reproduce, because `images/` is not tracked by git.

## What Changes

- Add a curated **representative gallery** of ~15–25 images, selected from the Phase I predictions, grouped into categories:
  - **Confident mistakes**: animals predicted as a Pokémon with confidence > 50 % (e.g. bison/cattle → Bouffalant, antelope → Sawsbuck, pigeon → Unfezant, cat → Mightyena, reindeer → Wyrdeer). The threshold is lower than Phase I's 70 % so that more examples and pairs are available (514 vs. 252 images in the animals dataset); it is configurable.
  - **Style triplets**: the same AM-2k photo in its original, background-removed and cartoonized version, especially photos whose confident mistake disappears after cartoonizing (109 such photos at > 50 %, 46 of them cattle → Bouffalant).
  - **Properly uncertain**: animals with low confidence / high entropy.
  - **Pokémon controls**: correctly classified Pokémon images of the classes that the mistakes are mapped to.
- Selection is semi-automatic: rules propose ranked candidates from the prediction files, the user picks the final images by eye.
- The selection is stored in a **versioned manifest** (tracked by git); the image files are copied from the manifest into `images/phaseII_representatives/` (local, like all images).
- The gallery can be loaded like the other datasets, keeping each image's category and Phase I prediction.

## Capabilities

### New Capabilities

- `representative-gallery`: selection, storage, reconstruction and loading of the curated set of example images used by the Phase II explanations.

### Modified Capabilities

<!-- none -->

## Impact

- New code in `src/` (candidate selection, manifest handling, gallery loading); a selection section in `phase2_analysis_AI.ipynb`.
- New tracked file: the gallery manifest.
- New local folder: `images/phaseII_representatives/` (gitignored).
- Reads existing `predictions/*_predictions.csv`; no new dependencies, no model inference needed.
- Prerequisite for the change `add-where-and-what-explanations`.
