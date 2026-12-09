"""
Asset bundle for the dashboard, so it runs on a fresh machine (e.g. Streamlit Community
Cloud) without the local datasets, predictions or caches.

assets/dashboard/ (committed, derived data only - no Pokémon artwork):
- pokemon_embeddings.npz  CLS embeddings of all Pokémon images, layers 1..12, float16
- pokemon_index.csv       image path relative to the Kaggle dataset's images/ folder, label
- gallery.csv             gallery examples (manifest rows + file to load)
- gallery/                the animal photos of the gallery (Pokémon controls are loaded
                          from the Kaggle download instead)
- meta.json               model id, dataset, creation date
- layer_reference.json    gallery medians per block for the "Inside the model" view

The Pokémon images come from the original Kaggle dataset at runtime (pokemon_image_root()).
Create/refresh the bundle with: python -m scripts.export_dashboard_assets
"""

import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain_examples import NUM_LAYERS, PokemonBank, model_slug, pokemon_embeddings

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets" / "dashboard"
LOCAL_POKEMON_DIR = REPO_ROOT / "images" / "pokemon"
KAGGLE_DATASET = "hlrhegemony/pokemon-image-dataset"
LOCAL_PREFIX = "images/pokemon/"


# --- Export (run locally, needs the local caches) ------------------------------------


def export_assets(model, image_processor, manifest, out_dir=ASSETS_DIR):
    """Write the bundle from the local embeddings cache and the gallery manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays, index = {}, None
    for L in range(1, NUM_LAYERS + 1):
        emb, index, _ = pokemon_embeddings(model, image_processor, L)
        arrays[f"layer{L}"] = emb.astype(np.float16)
    np.savez(out_dir / "pokemon_embeddings.npz", **arrays)
    index = index.assign(image_path=index["image_path"].str.replace(LOCAL_PREFIX, "", regex=False))
    index.to_csv(out_dir / "pokemon_index.csv", index=False)

    # Gallery: animal photos are copied, Pokémon controls point into the Kaggle dataset
    gallery_dir = out_dir / "gallery"
    if gallery_dir.exists():
        shutil.rmtree(gallery_dir)
    gallery_dir.mkdir()
    rows = []
    for row in manifest.to_dict("records"):
        if row["source_dataset"] == "pokemon":
            row["file"] = "pokemon:" + row["source_path"].replace(LOCAL_PREFIX, "", 1)
        else:
            name = Path(row["gallery_path"]).name
            shutil.copy2(REPO_ROOT / row["gallery_path"], gallery_dir / name)
            row["file"] = f"gallery/{name}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "gallery.csv", index=False)

    meta = {
        "model": model.name_or_path,
        "model_slug": model_slug(model),
        "pokemon_dataset": KAGGLE_DATASET,
        "n_pokemon_images": int(len(index)),
        "layers": NUM_LAYERS,
        "created": date.today().isoformat(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


# --- Loading (dashboard) ----------------------------------------------------------------


def export_layer_reference(model, image_processor, out_dir=ASSETS_DIR):
    """Write layer_reference.json (gallery medians for the "Inside the model" view) from the
    gallery images already in the bundle. Does not touch the large embeddings file."""
    from src.explain_layers import layer_reference

    out_dir = Path(out_dir)
    gallery = load_gallery(LOCAL_POKEMON_DIR if LOCAL_POKEMON_DIR.is_dir() else pokemon_image_root(), out_dir)
    reference = layer_reference(model, image_processor, list(gallery["path"]))
    reference["created"] = date.today().isoformat()
    path = out_dir / "layer_reference.json"
    path.write_text(json.dumps(reference, indent=1))
    return path


def load_layer_reference(assets_dir=ASSETS_DIR):
    path = Path(assets_dir) / "layer_reference.json"
    return json.loads(path.read_text()) if path.exists() else None


def pokemon_image_root(prefer_local=True):
    """Folder with <Pokémon>/<file> images: local images/pokemon if present, else Kaggle download."""
    if prefer_local and LOCAL_POKEMON_DIR.is_dir() and any(LOCAL_POKEMON_DIR.iterdir()):
        return LOCAL_POKEMON_DIR
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET)) / "images"


def load_bank(image_root, assets_dir=ASSETS_DIR):
    """PokemonBank from the bundle, with image paths resolved against image_root."""
    assets_dir = Path(assets_dir)
    data = np.load(assets_dir / "pokemon_embeddings.npz")
    embeddings = {L: data[f"layer{L}"] for L in range(1, NUM_LAYERS + 1)}
    index = pd.read_csv(assets_dir / "pokemon_index.csv")
    index["image_path"] = [str(Path(image_root) / p) for p in index["image_path"]]
    return PokemonBank(embeddings, index)


def missing_images(bank):
    """Indexed Pokémon images that do not exist under the image root (should be empty)."""
    return [p for p in bank.index["image_path"] if not Path(p).exists()]


def load_gallery(image_root, assets_dir=ASSETS_DIR):
    """Gallery examples with an absolute "path" column (animal photos from the bundle,
    Pokémon controls from the image root)."""
    assets_dir = Path(assets_dir)
    gallery = pd.read_csv(assets_dir / "gallery.csv", keep_default_na=False)
    gallery["path"] = [
        str(Path(image_root) / f.split(":", 1)[1]) if f.startswith("pokemon:") else str(assets_dir / f)
        for f in gallery["file"]
    ]
    return gallery


def load_meta(assets_dir=ASSETS_DIR):
    return json.loads((Path(assets_dir) / "meta.json").read_text())
