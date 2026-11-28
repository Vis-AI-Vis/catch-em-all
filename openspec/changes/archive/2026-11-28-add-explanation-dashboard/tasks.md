# Tasks

## 1. Setup

- [x] 1.1 Install `streamlit` and `kagglehub` into the `ai-and-vis` environment and pin them in `requirements.txt` (with the CPU-only PyTorch index for the cloud); verify `streamlit --version` runs and `pip install -r requirements.txt --dry-run` resolves
- [x] 1.2 Add the in-memory caches to `src/explain_examples.py` (embeddings per model/layer; bounded float16 patch-token cache for region matches); verify in a script that a second `neighbours()` / `region_matches()` call does not read the `.npy` files or re-embed Pokémon images again and returns the same results as before

## 2. Asset bundle

- [x] 2.1 Check the `kagglehub` download of `hlrhegemony/pokemon-image-dataset`: folder structure vs. local `images/pokemon/` and whether it works without Kaggle credentials; verify by comparing file lists (report differences)
- [x] 2.2 Write `scripts/export_dashboard_assets.py` (float16 embeddings for 12 layers, index with dataset-relative paths, gallery animal examples) into `assets/dashboard/`; verify no file exceeds 100 MB, no Pokémon image is included, and neighbours computed from the bundle match those from the local cache

## 3. Dashboard skeleton

- [x] 3.1 Create `dashboard.py` with `st.cache_resource` loading of model, processor, the bundled 12-layer Pokémon embeddings and the Pokémon image location (local folder or `kagglehub` download, with progress message); verify with `AppTest` that the app starts without errors, and in a fresh clone in a temp folder that it starts without `images/`, `predictions/` or `models/`
- [x] 3.2 Add the sidebar input: image upload (JPG/PNG/WebP, downscaled to ≤ 1024 px) and gallery example picker (with category and reason); verify with `AppTest` that both an uploaded file and a gallery example are accepted and that an unreadable file shows an error instead of crashing

## 4. Explanation panels

- [x] 4.1 Top-5 guesses panel and the "Pokémon to explain" selector; verify with `AppTest` that five guesses are listed in descending order and selecting another guess changes the explained Pokémon
- [x] 4.2 Grad-CAM and occlusion panels side by side with agreement score and opacity slider, using `st.cache_data` keyed by image hash + target; verify that changing the opacity does not recompute the maps (timing/log) and that a new target recomputes them
- [x] 4.3 Nearest Pokémon images panel with layer slider (1–12); verify that changing the layer changes the reported layer and neighbours
- [x] 4.4 "This looks like that" panel with outlined regions; verify it renders for a gallery example and an uploaded image
- [x] 4.5 Plain-language captions for every panel (non-ML wording); verify each panel has a caption by reading the rendered `AppTest` markdown

## 5. Style triplet comparison

- [x] 5.1 Add the "Style triplet" tab for triplet examples (original / background removed / cartoonized: top guess, Grad-CAM, top-3 neighbours); verify with `AppTest` for triplet T1 that three columns render with the expected Phase I predictions (Bouffalant, Bouffalant, Raichu)

## 6. Integration, deployment and documentation

- [x] 6.1 Measure: second image in the same session is explained within a few seconds and resources are not reloaded; run the dashboard in the browser once (`streamlit run dashboard.py`) and verify the full page visually with a screenshot from the user or a manual check
- [x] 6.2 Add the "About / data sources" section with credits and links; verify with `AppTest` that it names the Kaggle dataset, AM-2k, the animal dataset, the model and © Nintendo / Game Freak
- [x] 6.3 Write `docs/dashboard.md` (local start, Streamlit Community Cloud deployment steps, optional Kaggle secrets) and measure the app's memory locally (process RSS after a few images); verify the steps are complete and memory is reported
- [x] 6.4 Update `CLAUDE.md` (how to start the dashboard, caching behaviour) and add an entry to `docs/ai-interaction-log.md`; verify both mention `streamlit run dashboard.py`

## Workflow follow-up

- A team member deploys the app on Streamlit Community Cloud following `docs/dashboard.md`; fix any cloud-specific issues found there.
- Archive the change after the user has tried the dashboard.
