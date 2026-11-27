# Tasks

## 1. Candidate proposal

- [ ] 1.1 Create `src/gallery.py` with a loader that reads all prediction CSVs and converts `image_path` to repo-relative paths; verify in the notebook that all paths resolve to existing files
- [ ] 1.2 Implement candidate functions for "confident mistake" (threshold parameter, default 0.5) and "properly uncertain"; verify in the notebook that confident candidates all have confidence > 0.5, that the animals dataset yields 514 images / 136 pairs, and that threshold 0.7 reproduces Phase I (252 images)
- [ ] 1.3 Implement "style triplet" candidates (match AM-2k datasets by `<class>/<stem>`, flips ranked first); verify that 109 flips are found at 0.5, with cattle → Bouffalant (46) the most frequent
- [ ] 1.4 Implement "Pokémon control" candidates; verify that each predicted Pokémon of the chosen mistakes has at least one correct control image or is reported as missing

## 2. Curation in the notebook

- [ ] 2.1 Add a "Representative gallery" section to `phase2_analysis_AI.ipynb` that shows candidate thumbnails per category with label, prediction and confidence; verify visually that thumbnails render
- [ ] 2.2 Curate the final ~15–25 images together with the user (selection + one-line reason each); verify the user approves the selection

## 3. Manifest and gallery folder

- [ ] 3.1 Implement manifest save/load at `data/phaseII_representatives.csv` with the spec fields; verify the saved file contains no absolute paths and round-trips unchanged
- [ ] 3.2 Implement building `images/phaseII_representatives/<category>/` from the manifest (report missing sources, idempotent); verify by building twice and comparing file counts with the manifest
- [ ] 3.3 Implement `GalleryDataset` (model input + manifest metadata, category filter); verify in the notebook that a forward pass on the gallery reproduces the Phase I predicted labels

## 4. Documentation

- [ ] 4.1 Update `CLAUDE.md` (data and caching section) with the manifest and gallery folder; add an entry to `docs/ai-interaction-log.md`; verify both files mention the manifest path
