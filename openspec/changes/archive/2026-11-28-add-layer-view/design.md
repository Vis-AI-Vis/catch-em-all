# Design

## Context

- Existing building blocks: `grad_cam()` (one block, token-wise weighting, logit gradient, input requires grad so frozen weights work), `occlusion()`, `agreement()` in `src/explain_saliency.py`; `PokemonBank` (normalized float16 CLS embeddings for layers 1–12), `cls_embeddings()`, `_forward()` in `src/explain_examples.py`; the dashboard caches per-image results by image hash (`st.cache_data`) and holds model + bank in `st.cache_resource`.
- Probe on 4 gallery images (scratch script, before planning):
  - All 12 block maps from **one forward + one backward pass** with hooks on every `layernorm_before`: 0.08–0.15 s. Peak memory ≈ 1.5 GB (unchanged).
  - Per-block agreement with occlusion is strongly image-dependent (bison high in blocks 2–4 and 9–10; antelope low everywhere) → a single image cannot justify block 10; a **gallery median** is needed as reference.
  - Outlier tokens (max / median patch-token norm of the block outputs) peak in **blocks 6–8 (≈ 35×)**, not only at the end → the earlier explanation "artefacts only in the last block" was too simple; the view shows the measured profile.
  - Nearest Pokémon per layer: bison = Bouffalant from layer 8, antelope = Sawsbuck from layer 10, koala never settles, cartoonized cattle ends with Raichu/Dragonite.
  - `cls_embeddings()` must get outputs of a no-grad forward pass (tensors requiring grad cannot be converted to numpy).
- Pokémon reference images: the bank index lists image paths and labels; 15 Pokémon predicted for animals have no dataset image (e.g. Wyrdeer).

## Goals / Non-Goals

**Goals:**
- One new module with pure computation (`src/explain_layers.py`), reused by notebook and dashboard.
- Dashboard tab readable by non-ML viewers; numbers always paired with a sentence on how to read them.
- No measurable slowdown of the main explanation; the tab reuses cached occlusion results.

**Non-Goals:**
- Linear probes, logit lens per layer, attention-head maps, base-model or fine-tuned-model comparisons (later candidates).
- Changing the block used by the main Grad-CAM panel.

## Decisions

1. **Per-block Grad-CAM in one pass** (`grad_cam_all_blocks`): forward hooks on all 12 `layernorm_before` outputs call `retain_grad()`; one backward from the target logit; token-wise weighting and normalization exactly as `grad_cam()` (verified by comparing block 10). Alternative: 12 calls to `grad_cam()` — 12× the cost.

2. **Agreement per block** reuses `agreement()` against one occlusion map (computed once per image + target, cached in the dashboard already).

3. **Gallery reference precomputed** (`layer_reference.json` in `assets/dashboard/`, written by the export script): per-block median and quartiles of agreement over the 25 gallery images (each for its top-1 class), plus median outlier profile. Few KB; avoids running occlusion on 25 images at app start.

4. **Outlier profile** from the hidden states of the no-grad forward pass: per layer, max / median L2 norm over the 196 patch tokens, and the top-3 patch positions (to mark them on the image). Labelled in plain language as "a few patches with extreme values (the model's 'scratch space')", with the caveat that this is an observation, not a full explanation.

5. **Nearest Pokémon per layer** uses `PokemonBank.similarity()` for each layer on the CLS embeddings of the same no-grad pass (12 matrix products, < 0.1 s). "Stable from layer L" = smallest L such that the nearest label equals the final prediction for every layer ≥ L; none if layer 12 differs.

6. **Dashboard tab layout** ("🧠 Inside the model"): (a) diagram drawn with matplotlib boxes/arrows (image → patches → 12 block boxes coloured by early/middle/late → summary → Pokémon), with three short text columns for early/middle/late; (b) 12 small heatmaps in two rows of six, titled "Block n", block 10 outlined; (c) line chart: agreement per block for this image vs. gallery median band, block 10 marked, caveat caption; (d) bar/line chart of outlier strength per block; (e) row of 12 thumbnails "nearest Pokémon at layer n", stable layer highlighted with a sentence ("From layer 8 on, the model's closest Pokémon is already Bouffalant").

7. **Picture of the top guess:** the first image of the top-1 label in the bank index (any image of that Pokémon is fine; same dataset as the neighbours); a placeholder note if the Pokémon has no image. Shown once, next to the top-guesses chart — not one picture per guess (user decision).

8. **Notebook section** mirrors (b)–(e) for 3 gallery images (bison, antelope triplet T3, koala) and prints the gallery-median table.

## Risks / Trade-offs

- [Per-block maps in early blocks are noisy / hard to read] → Same colour scale per block and short caption ("early blocks react to local details everywhere").
- [Viewers read "block 10 is best" as "the model decides at block 10"] → Explicit caveat next to the chart; the per-layer neighbours show where the answer forms.
- [Outlier-token interpretation is uncertain] → Present as measured profile with neutral wording; no causal claim.
- [Gallery reference becomes stale if the gallery changes] → Written by the same export script as the bundle; `meta.json` records the creation date.

## Decision update (during implementation): block 10 is not uniquely best

The full 12-block gallery reference (task 2.4) shows median agreement with occlusion of 0.42–0.52 for blocks 3–11 (except block 5: 0.18), with block 8 slightly highest (0.52, quartiles 0.32–0.68) and block 10 at 0.42 (0.20–0.53); blocks 1–2, 5 and 12 are clearly worse. Earlier only blocks 7, 9–12 had been compared. User decision: **keep block 10 as the default** (region matches at block 10 pair horns with horns), **correct the claim** everywhere ("blocks 3–11 similar, block 8 slightly best, last block clearly worse"), and **add a block selector** to the "where it looks" panel so viewers can compare blocks themselves. In the dashboard, Grad-CAM and occlusion are cached separately so changing the block does not recompute occlusion; region matches keep using the block-10 map.

## Implementation notes

- **Early layers:** in layers 1–2 every Pokémon is ≈ 0.99 similar to the image (gap top–median 0.004–0.012), so the "nearest" Pokémon there is close to chance. `nearest_per_layer` reports `gap_to_median` and `stands_out` (gap ≥ 0.02); the plot fades layers that don't stand out. The similarity method itself is unchanged, so earlier numbers stay valid.
- **Picture of the selected guess** instead of the top guess (user feedback): shown next to the guess selector and following the selection.
- **Panel layout:** "where it looks / where hiding hurts" uses three full-width rows (texts, sliders, images), so both images start on the same line; colour-bar side labels are omitted in the dashboard (explained in the captions) so nothing is cut off in narrow columns.
- **Memory:** `grad_cam_all_blocks` adds ≈ 0.4 GB at peak (a variant computing maps in gradient hooks instead of `retain_grad` used the same). Session peak ≈ 1.9 GB (was ≈ 1.5 GB); the user accepted this. The cloud limit is to be checked at deployment (`docs/dashboard.md`).
