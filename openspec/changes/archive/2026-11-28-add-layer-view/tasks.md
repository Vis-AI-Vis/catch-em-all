# Tasks

## 1. Picture of the top guess (dashboard polish)

- [x] 1.1 Show one image of the top-guessed Pokémon next to the top guesses in `dashboard.py` (any dataset image of that Pokémon from the bank index; placeholder note if none); verify with `AppTest` for the bison (Bouffalant image shown) and the reindeer upload (Wyrdeer → placeholder)

## 2. Layer analysis (computation)

- [x] 2.1 Create `src/explain_layers.py` with `grad_cam_all_blocks` (one backward pass, 12 maps); verify that its block-10 map equals `grad_cam()` (layer -3) on 3 gallery images and that it runs in < 0.5 s per image
- [x] 2.2 Add per-block agreement (against one occlusion map) and the outlier-token profile (max/median patch-token norm per layer, top-3 positions); verify on the bison that the profile peaks in blocks 6–8 as in the probe
- [x] 2.3 Add nearest Pokémon per layer with the "stable from layer" rule (works with a `PokemonBank`); verify bison → stable from layer 8, antelope (T3 background removed) → layer 10, koala → none
- [x] 2.4 Extend `scripts/export_dashboard_assets.py` to write `assets/dashboard/layer_reference.json` (per-block median and quartiles of agreement and outlier strength over the gallery); verify the file is a few KB and the block-10 median agreement matches the earlier gallery analysis (≈ 0.42)

## 3. Plots and notebook

- [x] 3.1 Add plots to `src/visualisation.py`: model diagram, 12-block heatmap grid (block 10 outlined), agreement-per-block chart with gallery band, outlier profile, nearest-Pokémon-per-layer strip; verify visually on the bison
- [x] 3.2 Add an "Inside the model" section to `phase2_analysis_AI.ipynb` (bison, T3 antelope, koala + gallery median table) with short observations; verify by running the section (notebook closed in VS Code while editing, then reverted/reopened)

## 4. Dashboard tab

- [x] 4.1 Add the "🧠 Inside the model" tab: diagram with plain-language early/middle/late texts, 12-block heatmaps for the selected Pokémon, agreement chart with gallery band and caveat, outlier profile, nearest Pokémon per layer with stable-layer sentence; reuse cached occlusion; verify with `AppTest` (no exceptions; caveat text present; selecting another guess changes the maps)
- [x] 4.2 Add a block selector (1–12, default 10) to the "where it looks" panel; cache Grad-CAM per block and occlusion separately; verify with `AppTest` that selecting block 8 changes map title and agreement and does not call occlusion again
- [x] 4.3 Correct the "block 10 agrees best" claim in `CLAUDE.md`, the notebook's saliency introduction and the `grad_cam()` docstring (blocks 3–11 similar, block 8 slightly highest, last block clearly worse); verify by searching for the old wording
- [x] 4.4 Measure: extra time for the tab per image and peak memory over a session; verify ≤ 1 s extra and peak memory ≈ 1.5 GB (record numbers in `docs/dashboard.md`)

## 5. Documentation

- [x] 5.1 Update `docs/dashboard.md` (new tab, `layer_reference.json`), `CLAUDE.md` (new module) and `docs/ai-interaction-log.md`; verify all three mention `src/explain_layers.py` or the new tab
