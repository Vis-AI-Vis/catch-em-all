# Design

## Context

- Phase I predictions are cached per dataset in `predictions/{name}_predictions.csv` (one row per image: path, true/predicted label, confidence, entropy, normalized entropy). The `image_path` column holds **absolute** paths for the newer files.
- The three AM-2k datasets (`am2k_original`, `am2k_bg_removed`, `am2k_bg_removed_cartoonized`) contain the same 2000 photos; they match by `<class>/<file stem>` (verified: 2000 matched triplets). Cartoonized files are always `.jpg`.
- The Pokémon dataset has only ~2–6 images per class (e.g. Bouffalant 2, Sawsbuck 6).
- `images/` is gitignored; `src/data.py::PokemonDataset` loads `<root>/<class>/<file>` folders.

## Goals / Non-Goals

**Goals:**
- A gallery that can be recreated exactly from a tracked file.
- Curation stays a quick, visual, human step in the notebook.

**Non-Goals:**
- No new model inference; selection uses only cached predictions.
- No automatic "best image" judgement (e.g. image quality scoring).
- No explanation methods (see change `add-where-and-what-explanations`).

## Decisions

1. **Manifest as CSV at `data/phaseII_representatives.csv`.**
   CSV is diff-friendly in git and readable with pandas, matching the existing prediction files. `data/` is tracked (only `*.zip` is ignored). Alternative: JSON/YAML — nicer for nesting, but triplets are expressed with a flat `group_id` column instead.

2. **Repo-relative paths in the manifest.** Paths are converted relative to the repo root (`REPO_ROOT` from `src/pokemon_classifier.py`), so the manifest works on every teammate's machine. Absolute paths in the existing CSVs are converted on read.

3. **New module `src/gallery.py`** with three groups of functions: candidate proposal (pure pandas on the prediction CSVs), manifest save/load, and build/load. The notebook does the visual curation (show candidate thumbnails, user writes the chosen indices), keeping the module free of plotting.

4. **Gallery file layout: `images/phaseII_representatives/<category>/<group>__<source-dataset>__<class>__<stem>.jpg`.** The category folder makes browsing easy; the composite file name keeps names unique (the same AM-2k stem appears in three datasets) and traceable. Alternative: mirror the source tree — rejected, it scatters one category over many folders.

5. **Loading reuses `PokemonDataset`-style behaviour** via a small `GalleryDataset` that reads the manifest instead of walking folders, returning `(pixel_values, idx)` plus a `meta(idx)` accessor for the manifest row. Walking the folder would lose category/triplet metadata.

6. **Candidate defaults:** top 5 per (animal, Pokémon) pair for confident mistakes, top 10 flips for triplets, top 10 by normalized entropy for uncertain animals, all correct images for each Pokémon control class. These are parameters, not fixed rules.

7. **Confidence threshold 0.5 (parameter), instead of Phase I's 0.7.** It roughly doubles the candidates (animals: 514 vs. 252 images, 136 vs. 61 pairs; cartoon flips: 109 vs. 52) and adds plausible pairs such as reindeer → Wyrdeer and deer → Stantler. Above 0.5, the top class outweighs all other classes combined, so the prediction is still a clear decision. The manifest stores each image's confidence, so results can still be reported at 0.7 for comparability with Phase I.

## Risks / Trade-offs

- [Curated selection is subjective / cherry-picked] → Store the selection reason per image and keep the candidate rules in code, so the report can state how images were chosen.
- [More pairs at 0.5 include one-off, possibly arbitrary mistakes (e.g. lion → Graveler)] → Rank pairs by frequency; prefer recurring pairs for the gallery, single odd cases only on purpose.
- [Few Pokémon controls per class (2–6)] → Include all available correct images of the target classes; note the limitation.
- [Source datasets differ between teammates' machines] → Build reports missing files instead of failing; manifest records the source dataset name.
- [Copying images doubles disk usage] → Negligible for ~25 images.
