"""
"How does the answer form?" - analysis of one image across the model's 12 blocks / layers.

- grad_cam_all_blocks():  Grad-CAM for every block in one backward pass
- agreement_per_block():  how well each block's map agrees with occlusion
- outlier_profile():      per layer, how far the most extreme patch tokens stand out
- nearest_per_layer():    the nearest Pokémon image at each layer, and from which layer on
                          it is already the model's final answer

All functions return plain data (no plotting); plots are in src/visualisation.py.
"""

import numpy as np
import pandas as pd
import torch

from src.explain_examples import NUM_LAYERS, _forward, cls_embeddings, local_bank
from src.explain_saliency import _class_id, _to_image_size, agreement, encoder_blocks, preprocess

GRID = 14  # 14 x 14 patches
MIN_GAP = 0.02  # nearest Pokémon must exceed the median similarity by this much to count as meaningful


def grad_cam_all_blocks(model, image_processor, image, target=None, device="cpu"):
    """
    Grad-CAM (token-wise, as grad_cam()) for all 12 blocks from one forward + one backward pass.

    Returns a dict with "maps" ({block: map at image size, values in [0, 1]}), "grids"
    ({block: 14 x 14, unnormalized}), "label" and "probability". Blocks are numbered 1..12.
    """
    img, pixels = preprocess(image, image_processor, device)
    pixels.requires_grad_(True)  # gradients flow even if the model's weights are frozen
    activations = {}

    def make_hook(block):
        def hook(_module, _inputs, output):  # must return None
            output.retain_grad()
            activations[block] = output
        return hook

    handles = [blk.layernorm_before.register_forward_hook(make_hook(b)) for b, blk in enumerate(encoder_blocks(model), 1)]
    try:
        model.zero_grad()
        logits = model(pixel_values=pixels).logits[0]
        class_id = _class_id(model, target, logits)
        logits[class_id].backward()
    finally:
        for handle in handles:
            handle.remove()

    grids, maps = {}, {}
    for block, act in activations.items():
        cam = torch.relu((act[0, 1:].detach() * act.grad[0, 1:]).sum(dim=-1))
        grid = cam.reshape(GRID, GRID).cpu().numpy()
        heat = _to_image_size(grid, img)
        heat = heat / heat.max() if heat.max() > 0 else heat
        grids[block], maps[block] = grid, np.clip(heat, 0, 1)
    return {
        "maps": maps,
        "grids": grids,
        "label": model.config.id2label[class_id],
        "probability": float(logits.detach().softmax(-1)[class_id]),
    }


def agreement_per_block(all_blocks, occlusion_result):
    """Agreement (Spearman) of every block's Grad-CAM with one occlusion map: {block: score}."""
    return {block: agreement({"grid": grid}, occlusion_result) for block, grid in all_blocks["grids"].items()}


def _hidden_states(model, image_processor, image, device="cpu"):
    _, pixels = preprocess(image, image_processor, device)
    return _forward(model, pixels)  # no-grad forward with hidden states


def outlier_profile(model, image_processor, image, top=3, outputs=None, device="cpu"):
    """
    Per layer (1..12): how strongly the largest patch-token norm exceeds the median one
    ("ratio"), and the (row, col) positions of the `top` strongest patch tokens.
    A few patches with extreme values are a known Vision-Transformer phenomenon; in this
    model they are strongest around blocks 6-8.
    Returns a DataFrame with columns layer, ratio, positions.
    """
    outputs = outputs or _hidden_states(model, image_processor, image, device)
    rows = []
    for layer in range(1, NUM_LAYERS + 1):
        norms = outputs.hidden_states[layer][0, 1:].norm(dim=-1).cpu().numpy()
        strongest = np.argsort(norms)[::-1][:top]
        rows.append({
            "layer": layer,
            "ratio": float(norms.max() / np.median(norms)),
            "positions": [tuple(int(v) for v in divmod(int(i), GRID)) for i in strongest],
        })
    return pd.DataFrame(rows)


def nearest_per_layer(model, image_processor, image, bank=None, outputs=None, device="cpu"):
    """
    The most similar Pokémon dataset image at every layer (1..12), and the first layer from
    which the nearest Pokémon is the model's final prediction at every later layer
    ("stable_from"; None if it never is).
    Similarities are only comparable within a layer: in early layers all Pokémon are ~0.99
    similar, so "stands_out" marks layers where the nearest exceeds the median by MIN_GAP.
    Returns a dict with "table" (DataFrame: layer, label, similarity, image_path,
    gap_to_median, stands_out), "prediction" and "stable_from".
    """
    bank = bank or local_bank(model, image_processor, device)
    outputs = outputs or _hidden_states(model, image_processor, image, device)
    embeddings = cls_embeddings(model, outputs)
    rows = []
    for layer in range(1, NUM_LAYERS + 1):
        similarity = bank.similarity(embeddings[layer][0], layer)
        best = int(np.argmax(similarity))
        gap = float(similarity[best] - np.median(similarity))
        rows.append({
            "layer": layer,
            "label": bank.index["label"].iloc[best],
            "similarity": float(similarity[best]),
            "image_path": bank.index["image_path"].iloc[best],
            # In early layers every Pokémon is ~0.99 similar, so the "nearest" one is close
            # to chance; it only means something if it stands out from the rest.
            "gap_to_median": gap,
            "stands_out": gap >= MIN_GAP,
        })
    table = pd.DataFrame(rows)
    prediction = model.config.id2label[int(outputs.logits[0].argmax())]

    stable_from = None
    for layer in range(NUM_LAYERS, 0, -1):
        if table["label"].iloc[layer - 1] != prediction:
            break
        stable_from = layer
    return {"table": table, "prediction": prediction, "stable_from": stable_from}


def analyse_layers(model, image_processor, image, occlusion_result, target=None, bank=None, device="cpu"):
    """Everything for the "Inside the model" view of one image (one no-grad pass is shared)."""
    outputs = _hidden_states(model, image_processor, image, device)
    blocks = grad_cam_all_blocks(model, image_processor, image, target, device)
    return {
        "blocks": blocks,
        "agreement": agreement_per_block(blocks, occlusion_result),
        "outliers": outlier_profile(model, image_processor, image, outputs=outputs, device=device),
        "nearest": nearest_per_layer(model, image_processor, image, bank=bank, outputs=outputs, device=device),
    }


def layer_reference(model, image_processor, images, device="cpu"):
    """
    Gallery reference for the "Inside the model" view: per block, the median and quartiles
    of the Grad-CAM/occlusion agreement (each image explained for its top-1 class) and of
    the outlier ratio, over the given images. Returns a JSON-serializable dict.
    """
    from src.explain_saliency import occlusion

    agreements, ratios = [], []
    for image in images:
        occ = occlusion(model, image_processor, image, device=device)
        blocks = grad_cam_all_blocks(model, image_processor, image, device=device)
        agreements.append([agreement_per_block(blocks, occ)[b] for b in range(1, NUM_LAYERS + 1)])
        ratios.append(list(outlier_profile(model, image_processor, image, device=device)["ratio"]))

    def summary(values):
        values = np.asarray(values, dtype=float)
        return {
            "median": np.nanmedian(values, axis=0).round(3).tolist(),
            "q25": np.nanpercentile(values, 25, axis=0).round(3).tolist(),
            "q75": np.nanpercentile(values, 75, axis=0).round(3).tolist(),
        }

    return {"blocks": list(range(1, NUM_LAYERS + 1)), "n_images": len(images),
            "agreement": summary(agreements), "outlier_ratio": summary(ratios)}
