# Explanation dashboard

Interactive dashboard for the Phase II explanations: upload a photo (or pick a gallery example) and see the model's top guesses (with a picture of the selected Pokémon), where it looks (Grad-CAM, block selectable, default 10), where hiding hurts (occlusion), the most similar Pokémon images and "this looks like that" region matches.

Tabs: **Explanation** · **Same photo, 3 versions** (original / background removed / cartoonized) · **Inside the model** (model diagram, Grad-CAM for all 12 blocks, agreement with occlusion per block vs. the gallery, outlier tokens per layer, nearest Pokémon per layer and the layer from which the answer is stable; computed by `src/explain_layers.py`) · **About / data sources**.

## Run locally

```bash
pyenv activate ai-and-vis
pip install -r requirements.txt
streamlit run dashboard.py        # from the repo root; opens http://localhost:8501
```

Nothing has to be precomputed:

| What | Where it comes from |
|---|---|
| Pokémon representations (12 layers, float16, 46 MB) | `assets/dashboard/pokemon_embeddings.npz` (committed) |
| Pokémon images | local `images/pokemon/` if present, otherwise downloaded once from Kaggle via `kagglehub` (≈ 60 MB, no login needed) |
| Model weights | local `models/` if present, otherwise downloaded once from Hugging Face (≈ 330 MB) |
| Gallery examples | `assets/dashboard/gallery/` + `gallery.csv` (animal photos; Pokémon controls come from the Kaggle download) |
| Gallery reference for "Inside the model" | `assets/dashboard/layer_reference.json` (median/quartiles per block over the 25 gallery images, 1 KB) |

First start on a fresh machine: ≈ 45 s (downloads). Afterwards each new image takes ≈ 3–3.5 s including all tabs (the "Inside the model" tab adds ≈ 0.1–0.3 s of computation); moving the sliders, changing the Grad-CAM block or switching tabs reuses cached results (occlusion is never recomputed for a block change).

## Deploy on Streamlit Community Cloud

Done once by a team member with access to the GitHub repository `Vis-AI-Vis/catch-em-all`:

1. Make sure the branch with `dashboard.py`, `requirements.txt` and `assets/dashboard/` is pushed to GitHub.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app** → **Deploy a public app from GitHub**.
3. Choose repository `Vis-AI-Vis/catch-em-all`, the branch, and main file path `dashboard.py`.
4. Under **Advanced settings**, select **Python 3.11**. Secrets are not needed (the Kaggle dataset downloads without login). If Kaggle ever requires a login, add `KAGGLE_USERNAME` and `KAGGLE_KEY` here as secrets — never commit them.
5. Optionally choose a custom URL (e.g. `catch-em-all`), then **Deploy**. The first start takes a few minutes (installing PyTorch, downloading model and images).

To check after deploying:

- **PyTorch CPU build:** `requirements.txt` points pip to the CPU-only PyTorch index (`--extra-index-url https://download.pytorch.org/whl/cpu`) so the install stays small. Whether the pinned `torch==2.15.0` exists there for Linux could not be checked from the development machine; if the install fails, look at the deploy log and adjust the torch pin.
- **Memory:** measured locally (macOS, peak process memory over a session with a gallery example, another block, another guess, the 3-version tab, the "Inside the model" tab and two uploads): **≈ 1.9 GB** (≈ 1.5 GB before the "Inside the model" tab; computing Grad-CAM for all 12 blocks in one backward pass adds ≈ 0.4 GB at peak — accepted by the team). Most of it is PyTorch itself plus the model; the first forward pass alone adds ≈ 0.35 GB. Already reduced: frozen model weights for Grad-CAM (−0.9 GB) and batches of 8 instead of 32. If the app is stopped for exceeding the memory limit, check Streamlit's current resource limits; further options are a smaller patch-token cache (`PokemonBank(patch_cache_size=...)`) or dropping layers 1–11 from the bundle (disables the layer slider).

## Updating the bundle

`assets/dashboard/` is created from the local caches (needs `images/pokemon/`, the embeddings cache and the gallery):

```bash
python -m scripts.export_dashboard_assets                          # full bundle
python -m scripts.export_dashboard_assets --layer-reference-only   # only layer_reference.json (does not touch the 46 MB file)
```

Only re-run when the model or the gallery changes — every run adds another ≈ 50 MB copy to the git history.

## Credits

Shown in the app's "About / data sources" tab: Pokémon Image Dataset (hlrhegemony, Kaggle), Animal Image Dataset (90 animals, Kaggle), AM-2k (MIT license; required citation: Li, Zhang, Maybank, Tao, *Bridging Composite and Real: Towards End-to-end Deep Image Matting*, IJCV 2021), the model `skshmjn/Pokemon-classifier-gen9-1025` (Hugging Face), and Pokémon © Nintendo / Creatures Inc. / Game Freak. No Pokémon artwork is stored in the repository.
