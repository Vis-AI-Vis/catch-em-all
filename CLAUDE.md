# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Context

University project (JKU, "AI and Visualisation"). See @README.md for the full goal, datasets and model links.

We study out-of-distribution (OOD) misidentifications of a Pokémon classifier (ViT-base, `skshmjn/Pokemon-classifier-gen9-1025`, 1025 classes) on real-world animal photos.

- **Phase I (done, without AI help):** `phase1_analysis_nonAI.ipynb` analysed confidence and entropy to find which visual triggers (background, cartoon style, …) cause high-confidence misidentifications. The written results are in `results.ipynb`. `FG_OOD_Preliminary_Analysis_Reformatted.ipynb` is a teammate's preliminary report on the AM-2k foreground images. Key findings: the model is reliable on Pokémon (~98% accuracy). On animals, confidence is mostly low and entropy high. A small tail of confident mistakes is concentrated in a few pairs (e.g. cattle → Bouffalant, antelope → Sawsbuck). Removing the background barely matters, and cartoonizing lowers entropy slightly.
- **Phase II (current, with AI help):** `phase2_analysis_AI.ipynb`. Open the black box: trace across layers how a real photo gets pulled into a Pokémon cluster, or how the model stays properly uncertain. Possibly compare against the un-fine-tuned base model `google/vit-base-patch16-224` to see where fine-tuning warps the representation.

## Phase II goals

Build visualisations that explain how the model decides. Candidate methods include, but are not limited to: partial dependence plots, local surrogates (LIME), Shapley values (SHAP), saliency maps, Grad-CAM / attention rollout, nearest neighbours, prototypes and criticisms, and concept-based explanations (Network Dissection). The aim is to give an uninformed user a feel for the model's behaviour, ideally by example, and to combine the methods into **explorable explanations**, i.e. interactive widgets.

Inspiration:
- https://distill.pub/2017/feature-visualization/
- https://jku-vds-lab.at/publications/2025_gfn-playground/
- https://visxai.io
- https://filwd.substack.com/p/things-you-can-now-ask-an-ai-when

## How to work with me

- Help with code planning and implementation, finding suitable visualisation tools, explaining results clearly, and iterating until I'm satisfied.
- **Fast iterations:** this is not a critical domain. Prefer lots of exploration and quick feedback over polish.
- Use **OpenSpec** proposals to plan larger changes.
- Code and visualisations go in a **Jupyter notebook** (Python, PyTorch, Hugging Face `transformers`, matplotlib/plotly). Reusable logic goes in `src/`.
- **Document the AI interaction.** At the end, the Phase II team must hand in a report covering code, visualisations, explanations *and* the interaction with the agent. OpenSpec changes record what was planned and built. In addition, at the end of each task, add an entry to `docs/ai-interaction-log.md` covering the request, what you did, and the outcome or decision (follow the format described there). Include dead ends and feedback, not only successes.

## Commands

There is no build, lint or test suite. The environment is the pyenv virtualenv `ai-and-vis` (Python 3.11), with dependencies pinned in `requirements.txt`. Notebooks should use this environment as their kernel. When you add a library, install it into this environment and add it to `requirements.txt`.

```bash
pyenv activate ai-and-vis
pip install -r requirements.txt

# Predict all datasets (or load cached predictions) and plot confidence vs. entropy.
# Must be run from the repo root as a module, because the code imports `src.*`.
python -m src.pokemon_classifier

# Explanation dashboard (Streamlit), see docs/dashboard.md
streamlit run dashboard.py
python -m scripts.export_dashboard_assets   # refresh assets/dashboard/ (only when model/gallery change)
```

Notebooks live in the repo root and import from `src` directly (`from src.pokemon_classifier import load_model, ...`), with `%autoreload 2` enabled.

**Dashboard (`dashboard.py`)** must run on a fresh machine (Streamlit Community Cloud):
- Never import `src.pokemon_classifier` in the dashboard. It lists the local dataset folders on import, and those don't exist on a fresh machine.
- It loads its data via `src/dashboard_assets.py`:
  - `assets/dashboard/` is committed and contains derived data only: float16 embeddings for 12 layers, the index, the gallery animal photos and `gallery.csv`.
  - The Pokémon images come from local `images/pokemon/` or a `kagglehub` download (`hlrhegemony/pokemon-image-dataset`, no login needed, same file layout).
  - The model comes from local `models/` or Hugging Face.
  - **Never commit Pokémon artwork.**
- Caching:
  - `st.cache_resource` holds the model (weights frozen with `requires_grad_(False)`, which saves ≈ 0.9 GB in Grad-CAM) and a `PokemonBank`.
  - `st.cache_data` holds the per-image results, keyed by the image's SHA1 hash.
- Batches of 8 keep memory down. The measured peak is ≈ 1.9 GB per session (≈ 1.5 GB without the 'Inside the model' tab).
- Test headless with `streamlit.testing.v1.AppTest`; it supports `file_uploader(...).upload(name, bytes, mime)`.

## Architecture

- `src/pokemon_classifier.py` is the core pipeline. It defines the path constants (`IMAGES_DIR`, `PREDICTIONS_DIR`, `MODELS_DIR`, per-dataset dirs) and `device`. It also has:
  - `load_model(model_id)`: downloads the weights into `models/` (HF cache dir).
  - `load_datasets()`
  - `predict_dataset()`: returns a per-image DataFrame plus the full softmax matrix.
  - `load_or_predict()`: a disk cache.
- `src/data.py`: `PokemonDataset` loads any `images/<dataset>/<class>/<file>` folder. The **class is the parent folder name**. With `label2id=None` (OOD animals) all labels are `-1`. `__getitem__` returns `(pixel_values, label_id, idx)`, and `get_paths(idx)` maps back to files.
- `src/preprocessing.py`: `cartoonize_image` and `create_cartoon_dataset` (OpenCV) build the `AM-2k_bg-removed-cartoonized` dataset with the same folder structure.
- `src/visualisation.py`: confidence-vs-entropy plots, static (matplotlib) and interactive/filterable (plotly HTML), plus `show_image_grid` for thumbnails.
- `src/gallery.py` (Phase II): the representative gallery. It proposes candidates from the cached predictions (no model needed), turns the chosen images into manifest rows (`entry`, `triplet_entries`), handles the manifest (`save_manifest`/`load_manifest`), copies the images (`build_gallery`), and loads them with `GalleryDataset`, which returns `(pixel_values, idx)` and has a `meta(idx)` accessor for the manifest row. This module self-contains its path constants and does not import the model.
- `src/explain_saliency.py` (Phase II, "where does it look"): `grad_cam` and `occlusion` return plain dicts (`map` at image size, `grid`, `label`, `probability`). `agreement` gives the Spearman correlation between the two. Defaults were chosen by testing on the gallery:
  - Grad-CAM: **block 10 (`layer=-3`), token-wise weighting** (gradient × activation per patch). Classic Grad-CAM on the last block marks mostly background. Block 10 is *not* uniquely best: over all 12 blocks, blocks 3–11 agree similarly with occlusion (block 8 slightly highest, 0.52 vs. 0.42; spreads overlap), and the first blocks and the last block are clearly worse. Block 10 is kept because region matches pair meaningful parts there. Don't claim "block 10 agrees best".
  - Occlusion: **64 px regions, stride 32, mean fill, log-probability drop**. The probability saturates at high confidence; a white fill is not neutral, since Pokémon images have white backgrounds.
  - Forward hooks must return `None`, otherwise they replace the layer output. In transformers 5 the blocks are at `model.vit.layers` (older versions: `model.vit.encoder.layer`); use `encoder_blocks(model)`.
- `src/explain_examples.py` (Phase II, "what does it see"):
  - `pokemon_embeddings`: cached CLS embeddings per layer. Layer 12 is the layer-normed CLS, exactly what the classifier reads.
  - `PokemonBank`: normalized float16 embeddings per layer plus an index, with a bounded patch-token cache. `local_bank()` builds one from the local cache (kept in memory), and `src.dashboard_assets.load_bank()` builds one from the bundle.
  - `neighbours`: cosine kNN over the Pokémon dataset. It takes `bank=` (default: the local bank) and excludes the query by `exclude_path` and by near-identical similarity.
  - `region_matches` ("this looks like that"): patch tokens at block 10. The default region is the Grad-CAM argmax, and white background patches are skipped. It searches the nearest neighbours plus all images of the top-3 classes.
  - `explain_image`: computes everything for one image. The plots are in `src/visualisation.py` (`show_saliency`, `show_saliency_row`, `show_neighbours`, `show_region_matches`, `show_explanation`).
- `src/explain_layers.py` (Phase II, "inside the model"):
  - `grad_cam_all_blocks`: 12 maps from one backward pass; block 10 is identical to `grad_cam(layer=-3)`. It costs ≈ 0.4 GB extra peak memory.
  - `agreement_per_block`, `outlier_profile`: patch-token norms; outliers peak around layers 6–8.
  - `nearest_per_layer`: includes the "stable from layer" rule. In layers 1–2, *all* Pokémon are ≈ 0.99 similar, so similarities are only comparable within a layer; `stands_out` marks layers where the nearest exceeds the median by ≥ 0.02.
  - `analyse_layers` bundles all of the above.
  - `layer_reference()` computes the gallery reference, stored in `assets/dashboard/layer_reference.json`.
- Phase II notebook figures saved to disk go to `output/phase2_explanations/`. Keep large figure loops out of the notebook output (`show_explanation(..., show=False)`), so the notebook stays small enough for git.

### Data and caching

- `images/`, `models/`, `predictions/` and `output/` are **gitignored and local only**. Datasets must be downloaded from the links in the README. Datasets: `pokemon` (in-distribution), `animals` (90 classes), `AM-2k-original`, `AM-2k-bg-removed` (the same 2000 photos cut out onto white using the AM-2k masks), and `AM-2k_bg-removed-cartoonized`.
- `load_or_predict` caches by **dataset name only**: `predictions/{name}_predictions.csv` (columns: `image_path, true_label_id, true_label, predicted_label_id, predicted_label, confidence, entropy, entropy_norm`) and `predictions/{name}_confidences.npy` (shape `(N, 1025)`; row order matches the CSV). To recompute, delete both files. If you predict with a different model, e.g. the ViT base model in Phase II, use a different dataset `name` or cache path, otherwise it silently loads the fine-tuned model's results.
- `predictions/predictions.csv` and `predictions/confidences.npy` are legacy files from before per-dataset caching (relative paths, no entropy columns).
- The "confident" threshold used throughout Phase I is **confidence > 0.70**. Phase II uses **> 0.5** by default (a parameter in `src/gallery.py`). Entropy is reported normalised by `log(1025)`.
- **Representative gallery (Phase II):** the curated example images are listed in `data/phaseII_representatives.csv`. This manifest is **tracked by git** and is the source of truth, with repo-relative paths, category, triplet `group_id`, Phase I prediction and the reason each image was chosen. The images are copies in `images/phaseII_representatives/<category>/` (local). Rebuild them with `build_gallery(load_manifest())`, which skips existing copies and removes files that are no longer in the manifest. Categories: `confident_mistake`, `style_triplet` (the same AM-2k photo in 3 versions, matched by `<class>/<file stem>`), `properly_uncertain`, `pokemon_control`. Run Phase II explanations on this gallery by default.
- **Embeddings cache (Phase II):** `predictions/embeddings/<model_slug>/pokemon_layer{1..12}.npy` plus `pokemon_index.csv` (row order). The model name is part of the path, so a base-model comparison never mixes caches. All 12 layers are computed in one pass (≈ 75 s on CPU). Delete the folder to recompute.
- **Running notebooks headless:** `nbclient`/`nbconvert` are not installed. The notebook can be run in VS Code, or cell by cell through `jupyter_client` (the `ai-and-vis` env has it).

# Final Presentation
- Context for the final presentation is given in FINAL_REPRESENTATION.md.