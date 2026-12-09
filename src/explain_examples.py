"""
"What does the model see?" - example-based explanations for the ViT Pokémon classifier.

- pokemon_embeddings(): image representations of the Pokémon dataset (cached on disk)
- neighbours():         the Pokémon images most similar to an input image
- region_matches():     "this looks like that": Pokémon image regions most similar to
                        one region of the input
- explain_image():      everything for one image (saliency + examples), for the
                        combined view in src/visualisation.py and a later dashboard

All functions return plain data (no plotting).
"""

import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import PokemonDataset
from src.explain_saliency import grad_cam, occlusion, agreement, preprocess, load_image, top_k

REPO_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_DIR = REPO_ROOT / "predictions" / "embeddings"
POKEMON_DIR = REPO_ROOT / "images" / "pokemon"
NUM_LAYERS = 12
FINAL_LAYER = NUM_LAYERS
MATCH_LAYER = 10  # patch tokens for "this looks like that" (same block as Grad-CAM)


# --- Representations ---------------------------------------------------------------


def model_slug(model):
    """File-system safe model name, e.g. 'skshmjn__Pokemon-classifier-gen9-1025'."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", model.name_or_path.replace("/", "__"))


def _forward(model, pixels):
    with torch.no_grad():
        return model(pixel_values=pixels, output_hidden_states=True)


def cls_embeddings(model, outputs):
    """
    CLS token of every layer: dict layer (1..12) -> array (batch, 768).
    Layer 12 is the final, layer-normed CLS token, i.e. exactly what the classifier reads;
    layers 1..11 are the raw outputs of those blocks.
    """
    with torch.no_grad():
        layers = {L: outputs.hidden_states[L][:, 0] for L in range(1, NUM_LAYERS)}
        layers[FINAL_LAYER] = model.vit.layernorm(outputs.hidden_states[NUM_LAYERS])[:, 0]
    return {L: v.cpu().numpy() for L, v in layers.items()}


def _patch_tokens(model, pixels, layer=FINAL_LAYER):
    """Patch tokens of a layer (1..12; 12 = final, layer-normed): (batch, 196, 768)."""
    outputs = _forward(model, pixels)
    with torch.no_grad():
        tokens = outputs.hidden_states[layer]
        if layer == FINAL_LAYER:
            tokens = model.vit.layernorm(tokens)
    return tokens[:, 1:]


def _background_patches(pixels, threshold=0.9, share=0.95):
    """
    True for patches that are (almost) plain white background: at least `share` of
    their pixels have all channels above `threshold` (pixel values scaled to [0, 1]).
    pixels: model input (batch, 3, 224, 224), normalized to [-1, 1] by the ViT processor.
    Returns (batch, 196) booleans.
    """
    white = ((pixels + 1) / 2 > threshold).all(dim=1).float()  # (batch, 224, 224)
    per_patch = torch.nn.functional.avg_pool2d(white[:, None], 16)[:, 0]  # (batch, 14, 14)
    return (per_patch >= share).flatten(1).cpu().numpy()


def _cache_paths(model, dataset, layer):
    folder = EMBEDDINGS_DIR / model_slug(model)
    return folder / f"{dataset}_layer{layer}.npy", folder / f"{dataset}_index.csv"


def pokemon_embeddings(model, image_processor, layer=FINAL_LAYER, batch_size=64, device="cpu"):
    """
    CLS embeddings of all Pokémon dataset images at a layer, plus an index DataFrame
    (image_path, label; same row order). Computed once for all 12 layers and stored under
    predictions/embeddings/<model>/ - the model name is part of the path, so embeddings of
    different models are never mixed. Returns (embeddings, index, loaded_from_disk).
    """
    emb_path, index_path = _cache_paths(model, "pokemon", layer)
    if emb_path.exists() and index_path.exists():
        return np.load(emb_path), pd.read_csv(index_path), True

    dataset = PokemonDataset(POKEMON_DIR, image_processor, label2id=None, name="pokemon")
    per_layer = {L: [] for L in range(1, NUM_LAYERS + 1)}
    for pixels, _, _ in tqdm(DataLoader(dataset, batch_size=batch_size), desc="Embedding Pokémon images"):
        for L, v in cls_embeddings(model, _forward(model, pixels.to(device))).items():
            per_layer[L].append(v)

    emb_path.parent.mkdir(parents=True, exist_ok=True)
    index = pd.DataFrame(
        {
            "image_path": [Path(p).relative_to(REPO_ROOT).as_posix() for p, _ in dataset.samples],
            "label": [Path(p).parent.name for p, _ in dataset.samples],
        }
    )
    index.to_csv(index_path, index=False)
    for L, parts in per_layer.items():
        np.save(_cache_paths(model, "pokemon", L)[0], np.concatenate(parts).astype(np.float32))
    return np.load(emb_path), index, False


def _normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


# --- Pokémon bank: representations + images, held in memory ------------------------


class PokemonBank:
    """
    The Pokémon dataset as needed for example-based explanations, held in memory:
    normalized CLS embeddings per layer (float16), an index (image_path, label) and a
    bounded cache of patch tokens for "this looks like that".

    image_path values are either repo-relative (local images/pokemon) or absolute (e.g. a
    kagglehub download); both work with REPO_ROOT / image_path.
    """

    def __init__(self, embeddings, index, patch_cache_size=500):
        self.embeddings = {L: _normalize(np.asarray(e, dtype=np.float32)).astype(np.float16) for L, e in embeddings.items()}
        self.index = index.reset_index(drop=True)
        self.patch_cache_size = patch_cache_size
        self._patches = OrderedDict()  # (layer, image_path) -> (tokens float16 (196, 768), background mask)

    def similarity(self, query, layer):
        """Cosine similarity of a (768,) query to every Pokémon image at a layer."""
        return self.embeddings[layer].astype(np.float32) @ _normalize(query)

    def patch_tokens(self, model, image_processor, paths, layer, batch_size=32, device="cpu"):
        """Normalized patch tokens and background masks of Pokémon images (cached)."""
        missing = [p for p in paths if (layer, p) not in self._patches]
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            batch = torch.cat([preprocess(REPO_ROOT / p, image_processor, device)[1] for p in chunk])
            tokens = _normalize(_patch_tokens(model, batch, layer).cpu().numpy()).astype(np.float16)
            for p, t, bg in zip(chunk, tokens, _background_patches(batch)):
                self._patches[(layer, p)] = (t, bg)
                if len(self._patches) > self.patch_cache_size:
                    self._patches.popitem(last=False)
        result = []
        for p in paths:
            self._patches.move_to_end((layer, p))
            result.append(self._patches[(layer, p)])
        return result


_LOCAL_BANKS = {}


def local_bank(model, image_processor, device="cpu"):
    """Bank built from the local embeddings cache (computed once if missing), kept in memory."""
    slug = model_slug(model)
    if slug not in _LOCAL_BANKS:
        embeddings = {}
        for L in range(1, NUM_LAYERS + 1):
            embeddings[L], index, _ = pokemon_embeddings(model, image_processor, L, device=device)
        _LOCAL_BANKS[slug] = PokemonBank(embeddings, index)
    return _LOCAL_BANKS[slug]


# --- Nearest neighbours ------------------------------------------------------------


def neighbours(model, image_processor, image, k=5, layer=FINAL_LAYER, exclude_path=None, bank=None, device="cpu"):
    """
    The k Pokémon dataset images most similar to the image (cosine similarity of the CLS
    embedding at the given layer). The query itself is excluded: by exclude_path
    (repo-relative source path) and by near-identical similarity (> 0.9999).
    bank: PokemonBank to search (default: the local embeddings cache).
    Returns a DataFrame with rank, image_path, label, similarity and layer.
    """
    bank = bank or local_bank(model, image_processor, device)
    index = bank.index
    _, pixels = preprocess(image, image_processor, device)
    query = cls_embeddings(model, _forward(model, pixels))[layer][0]
    similarity = bank.similarity(query, layer)

    result = index.assign(similarity=similarity)
    keep = result["similarity"] < 0.9999
    if exclude_path is not None:
        keep &= result["image_path"] != str(exclude_path)
    result = result[keep].nlargest(k, "similarity").reset_index(drop=True)
    return result.assign(rank=np.arange(1, len(result) + 1), layer=layer)[
        ["rank", "image_path", "label", "similarity", "layer"]
    ]


# --- "This looks like that" --------------------------------------------------------


def _patch_box(row, col, width, height, grid=14):
    """Pixel box (x0, y0, x1, y1) of a patch in an image of the given size."""
    return (col * width / grid, row * height / grid, (col + 1) * width / grid, (row + 1) * height / grid)


def region_matches(
    model,
    image_processor,
    image,
    k=5,
    region=None,
    cam=None,
    n_neighbours=10,
    n_classes=3,
    layer=MATCH_LAYER,
    skip_background=True,
    exclude_path=None,
    bank=None,
    batch_size=32,
    device="cpu",
):
    """
    "This looks like that": the Pokémon image regions most similar to one region of the
    input, compared as patch tokens of a layer (cosine similarity).

    region: (row, col) in the 14 x 14 patch grid; default: the patch with the highest
            Grad-CAM value for the top-1 class (pass cam to reuse a grad_cam() result).
    layer: layer of the patch tokens (1..12). Default 10, the layer Grad-CAM uses: there,
           a horn tip is matched to horns and tusks; in the final layer patch tokens are
           less local and matches land on arbitrary body parts.
    skip_background: ignore plain white background patches of the Pokémon images
            (otherwise many matches land on the white background).
    Searched images (candidate set): the n_neighbours nearest Pokémon images plus all
    Pokémon dataset images of the top n_classes predicted classes. At most one match
    (the best patch) per image, so the matches show different images.
    Returns a dict with "region", "region_box" (pixels in the input image), "matches"
    (DataFrame: image_path, label, row, col, box, similarity) and "candidates" (n images
    and classes searched).
    """
    img, pixels = preprocess(image, image_processor, device)
    if region is None:
        cam = cam or grad_cam(model, image_processor, img, device=device)
        region = tuple(int(i) for i in np.unravel_index(cam["grid"].argmax(), cam["grid"].shape))
    row, col = region
    query = _normalize(_patch_tokens(model, pixels, layer)[0, row * 14 + col].cpu().numpy())

    bank = bank or local_bank(model, image_processor, device)
    index = bank.index
    classes = [label for label, _ in top_k(model, pixels, n_classes)]
    near = neighbours(model, image_processor, img, n_neighbours, exclude_path=exclude_path, bank=bank, device=device)
    paths = list(dict.fromkeys(list(near["image_path"]) + list(index.loc[index["label"].isin(classes), "image_path"])))
    if exclude_path is not None:
        paths = [p for p in paths if p != str(exclude_path)]

    best = []
    for path, (tokens, background) in zip(paths, bank.patch_tokens(model, image_processor, paths, layer, batch_size, device)):
        sims = tokens.astype(np.float32) @ query  # (196,)
        if skip_background:
            sims = np.where(background, -np.inf, sims)
        best.append((path, int(sims.argmax()), float(sims.max())))

    labels = dict(zip(index["image_path"], index["label"]))
    rows = []
    for path, patch, sim in sorted(best, key=lambda t: -t[2])[:k]:
        r, c = divmod(patch, 14)
        w, h = load_image(REPO_ROOT / path).size
        rows.append({"image_path": path, "label": labels.get(path, Path(path).parent.name), "row": r, "col": c,
                     "box": _patch_box(r, c, w, h), "similarity": sim})
    return {
        "region": region,
        "region_box": _patch_box(row, col, img.width, img.height),
        "matches": pd.DataFrame(rows),
        "candidates": {"n_images": len(paths), "classes": classes, "n_neighbours": n_neighbours},
        "layer": layer,
    }


# --- Everything for one image ------------------------------------------------------


def explain_image(model, image_processor, image, meta=None, k=5, bank=None, device="cpu"):
    """
    All Phase II explanations of one image (a path or PIL image), e.g. for a gallery item
    (meta = GalleryDataset.meta(idx); its source_path is excluded from the neighbours).
    bank: PokemonBank to search (default: the local embeddings cache).
    Returns a dict: image, top_k, grad_cam, occlusion, agreement, neighbours,
    region_matches, meta.
    """
    img, pixels = preprocess(image, image_processor, device)
    exclude = meta.get("source_path") if meta else None
    cam = grad_cam(model, image_processor, img, device=device)
    occ = occlusion(model, image_processor, img, device=device)
    return {
        "image": img,
        "top_k": top_k(model, pixels, k),
        "grad_cam": cam,
        "occlusion": occ,
        "agreement": agreement(cam, occ),
        "neighbours": neighbours(model, image_processor, img, k, exclude_path=exclude, bank=bank, device=device),
        "region_matches": region_matches(model, image_processor, img, k, cam=cam, exclude_path=exclude, bank=bank, device=device),
        "meta": meta,
    }
