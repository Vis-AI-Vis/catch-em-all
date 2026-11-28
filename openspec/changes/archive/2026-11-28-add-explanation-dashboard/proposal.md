# Proposal

## Why

The Phase II explanations (top guesses, Grad-CAM, occlusion, nearest Pokémon neighbours, "this looks like that") exist only as notebook code and static figures. To give viewers without an ML background a feel for the model — the project's goal of an *explorable explanation* — and to have a compact live demo for the final presentation, the same explanations should be available in an interactive dashboard: upload an animal photo, see why the model thinks it is a Pokémon.

## What Changes

- New **Streamlit dashboard** (`dashboard.py`, started with `streamlit run dashboard.py` from the repo root) that explains one image at a time:
  - **Input:** upload an image (JPG/PNG/WebP) or pick an example from the representative gallery.
  - **Panels:** the model's top-5 guesses with probabilities; "Where it looks" (Grad-CAM overlay); "Where hiding hurts" (occlusion overlay) with the agreement score; the most similar Pokémon images; "This looks like that" region matches. Each panel has a short plain-language explanation.
  - **Interaction:** choose which of the top-5 guesses to explain (Grad-CAM, occlusion and region matches are recomputed for that Pokémon); a layer slider (1–12) for the nearest neighbours; an overlay opacity slider.
  - **Style-triplet view:** for gallery triplets, the original / background-removed / cartoonized versions side by side (prediction, Grad-CAM, nearest neighbours).
- The model and the precomputed Pokémon representations are **loaded once and kept in memory** across uploads and users; a new image only computes its own explanations (target: a few seconds on CPU).
- **Runs without local setup or precomputation:** a small committed asset bundle (`assets/dashboard/`: Pokémon representations of all 12 layers in float16 ≈ 46 MB, index, gallery manifest examples) plus downloads at first start — Pokémon images via `kagglehub` from the original Kaggle dataset, model weights from Hugging Face. No Pokémon artwork is committed.
- **Deployable on Streamlit Community Cloud** so anyone can open the dashboard in a browser without installing anything: CPU-only PyTorch requirements, memory-conscious caching, deployment instructions. The deployment itself (signing in at share.streamlit.io with GitHub) is done by a team member.
- An **"About / data sources"** section with credits for the Pokémon image dataset (Kaggle, hlrhegemony), AM-2k, the animal dataset, the model (skshmjn/Pokemon-classifier-gen9-1025) and Pokémon © Nintendo / Game Freak.
- Small additions to `src/explain_examples.py` so the in-memory reuse also benefits the notebook (memory cache for loaded embeddings and for Pokémon patch tokens used by region matches).

**Out of scope:** hosting other than Streamlit Community Cloud, layer-wise analysis beyond the neighbour layer slider, the AM-2k-focused gallery (separate change), user accounts or storing uploads.

## Capabilities

### New Capabilities

- `explanation-dashboard`: interactive web dashboard (local or on Streamlit Community Cloud) that explains the Pokémon classifier's prediction for an uploaded or example image using the existing saliency and example-based explanations.

### Modified Capabilities

<!-- none: saliency-explanations and example-based-explanations keep their requirements; the caching additions are implementation details -->

## Impact

- New file `dashboard.py` (repo root); small changes in `src/explain_examples.py` (in-memory caching), possibly `src/visualisation.py` (figure-returning helpers for Streamlit).
- New dependencies `streamlit` and `kagglehub` in `requirements.txt`; PyTorch pinned as CPU-only build for the cloud.
- New committed folder `assets/dashboard/` (~50 MB, derived data only) and an export script that creates it from the local caches.
- Locally, existing data is used when present (`images/pokemon/`, `images/phaseII_representatives/`); otherwise the app falls back to the bundle and downloads, exactly as on the cloud.
- Documentation: `docs/dashboard.md` (local start and cloud deployment), `CLAUDE.md`, `docs/ai-interaction-log.md`.
