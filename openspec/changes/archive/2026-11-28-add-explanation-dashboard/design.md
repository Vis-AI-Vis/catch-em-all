# Design

## Context

- All explanation logic already exists and returns plain data: `src/explain_saliency.py` (`grad_cam`, `occlusion`, `agreement`, `top_k`) and `src/explain_examples.py` (`pokemon_embeddings`, `neighbours`, `region_matches`, `explain_image`). Plots in `src/visualisation.py` draw onto given matplotlib axes (`show_saliency`, `show_neighbours`, `show_region_matches`).
- `pokemon_embeddings()` reads `.npy` files from disk on every call (fast, but not held in memory); `region_matches()` runs ~10–15 Pokémon images through the model per query; `explain_image()` runs the query through the model several times. Measured: ≈ 2 s per image on CPU.
- The gallery manifest (`data/phaseII_representatives.csv`) and `GalleryDataset` provide examples, categories, reasons and triplet groups.
- Streamlit is not installed; there is no test suite (verification by running).

## Goals / Non-Goals

**Goals:**
- One-file Streamlit app that reuses the `src/` functions unchanged in behaviour.
- Heavy resources (model, processor, embeddings of all 12 layers) loaded once per server process; per-image results cached so slider changes do not recompute.
- Readable for non-ML viewers: plain-language panel texts, consistent colours with the notebook.

**Non-Goals:**
- Hosting, authentication, multi-user scaling, storing uploads.
- Speed optimisation beyond caching (≈ 2–3 s per image is acceptable).
- New explanation methods.

## Decisions

1. **Streamlit over a static HTML dashboard or Gradio.** A static HTML page cannot run the model on uploaded images. Streamlit runs Python, so it calls the existing `src/` functions directly (one code base for notebook and dashboard) and has built-in upload, sliders, columns and caching. Gradio would also work but offers less layout control for a multi-panel view.

2. **Entry point `dashboard.py` in the repo root**, run with `streamlit run dashboard.py`. Being in the root makes `from src...` imports work exactly like in the notebooks (no path hacks).

3. **Caching strategy.**
   - `@st.cache_resource` for the model + image processor and for the Pokémon embeddings of all 12 layers (≈ 92 MB) — shared across sessions, loaded once per process.
   - `@st.cache_data` for per-image results keyed by image bytes + target class (+ layer for neighbours), so moving the opacity or layer slider does not recompute Grad-CAM/occlusion.
   - In `src/explain_examples.py`: a module-level memory cache in `pokemon_embeddings()` (keyed by model and layer) and a bounded memory cache of Pokémon patch tokens for `region_matches()` (keyed by image path; float16; cap ≈ 500 images ≈ 150 MB). Both also speed up the notebook and keep the dashboard code thin.

4. **Layout (one page):** sidebar with input (upload / gallery example), Pokémon to explain (radio over the top-5), neighbour layer slider, opacity slider. Main area: row 1 input + top-5 bar chart; row 2 Grad-CAM and occlusion side by side with agreement score; row 3 nearest Pokémon images; row 4 "this looks like that". Each panel has a heading and a short caption. A separate tab "Style triplet" appears for triplet examples.

5. **Rendering with matplotlib via `st.pyplot`**, reusing the existing plot helpers on given axes (one small figure per panel). This keeps visuals identical to the notebook. The top-5 chart uses a small matplotlib bar chart for the same reason. Alternative: plotly for hover tooltips — possible later, not needed now.

6. **Upload handling:** read with PIL, convert to RGB, downscale so the longest side is ≤ 1024 px (Grad-CAM/occlusion maps are upsampled to image size; very large photos would only slow down drawing). Unreadable files show `st.error` and stop the run for that input.

7. **Asset bundle + runtime downloads instead of local caches.** An export script (`scripts/export_dashboard_assets.py`) writes `assets/dashboard/`: the 12-layer Pokémon CLS embeddings as float16 (≈ 46 MB, < 100 MB per file), the index (image paths relative to the dataset root, labels) and the gallery examples needed by the picker. Derived numbers only, no artwork. At start the app resolves the Pokémon images: local `images/pokemon/` if present, otherwise `kagglehub.dataset_download("hlrhegemony/pokemon-image-dataset")` (cached on disk). Index paths are stored relative to the dataset root so both locations work; at startup the app checks that the indexed files exist and warns about missing ones. Alternatives: committing 224 px Pokémon images (≈ 28 MB) — simpler but redistributes artwork in public git history; computing embeddings on the cloud at start — several minutes of CPU on every cold start.

8. **Gallery examples on the cloud.** AM-2k / animal datasets are not available there. The gallery examples shown in the picker are taken from the gallery folder if present; for the cloud, the export script includes the 16 animal gallery images (≈ 2 MB, photos from AM-2k and the animal dataset, credited in the About section) and the Pokémon control examples are loaded from the Kaggle download. If redistributing the animal photos is not wanted, the picker falls back to uploads only.

9. **Streamlit Community Cloud.** `requirements.txt` uses the CPU-only PyTorch wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`) so the install fits the cloud's resources; Python version 3.11 is selected in the app settings. Memory: model (≈ 330 MB) + float16 embeddings (≈ 46 MB, converted to float32 per layer only when used) + bounded patch-token cache. Deployment steps (sign in at share.streamlit.io with GitHub, choose repo, branch and `dashboard.py`) are documented in `docs/dashboard.md`; a team member with access to the GitHub organisation performs them. If the Kaggle download requires credentials, they are provided via Streamlit secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`), never committed.

10. **Verification without a browser:** Streamlit's `streamlit.testing.v1.AppTest` runs the script headless; used to check that the app renders for a gallery example and for an uploaded file, that changing the selected guess / layer works, and that the second run reuses cached resources. A manual check in the browser follows.

## Risks / Trade-offs

- [`st.cache_data` hashing of large inputs] → Key per-image caches by the image bytes' hash, not by PIL objects.
- [Memory: embeddings + patch-token cache + model ≈ 0.6 GB] → Acceptable on the development machine; cap the patch-token cache.
- [Matplotlib figures leak memory in a long-running server] → Close every figure after `st.pyplot`.
- [Gallery images missing on a teammate's machine] → If `images/phaseII_representatives/` is incomplete, offer to build it from the manifest (or hide the example picker with a hint).
- [kagglehub layout differs from the local `images/pokemon/` (folder names, file names)] → Verify during implementation; index paths relative to the dataset root; startup check reports mismatches.
- [Cloud resource limits (memory, cold-start time)] → CPU-only torch, float16 embeddings, bounded caches; measure memory locally (process RSS) before deploying.
- [Copyright of Pokémon artwork and animal photos] → No Pokémon artwork in the repo (runtime download from the original source); credits in the app; the small set of animal gallery photos is credited and can be removed if needed.
- [Uploaded images unlike the training data (e.g. people, objects)] → Works the same; the plain-language texts remind that the model can only answer with a Pokémon.

## Implementation notes (added during implementation)

- **`PokemonBank` instead of loose module caches** (`src/explain_examples.py`): holds normalized float16 embeddings of all 12 layers, the index and a bounded (500 images) patch-token cache. `neighbours()`, `region_matches()` and `explain_image()` take an optional `bank=`; without it they use `local_bank()` (local embeddings cache, kept in memory), so the notebook is unchanged. Results are identical to before (max similarity difference 0.00004 from float16).
- **`src/dashboard_assets.py`** holds bundle export and loading (`export_assets`, `pokemon_image_root`, `load_bank`, `load_gallery`); `scripts/export_dashboard_assets.py` is a thin CLI around it.
- **Kaggle download verified:** works anonymously; the dataset's `images/` folder has exactly the 2,503 files of the local `images/pokemon/` (byte-identical sample), so the index only strips the `images/pokemon/` prefix.
- **Memory:** a first fresh-start test peaked at 2.3 GB. Two fixes: model weights frozen in the dashboard (`requires_grad_(False)`; Grad-CAM makes the *input* require a gradient instead, identical maps) saved ≈ 0.9 GB; batch size 8 instead of 32 for occlusion and region matches. Measured peak over a realistic session: ≈ 1.5 GB (macOS). PyTorch's first forward pass alone adds ≈ 0.35 GB.
- **Not verifiable locally:** availability of `torch==2.15.0` on the CPU wheel index for Linux (network check was not permitted) — to be checked in the Streamlit Cloud deploy log (documented in `docs/dashboard.md`).
