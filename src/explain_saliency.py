"""
"Where does the model look?" - class-specific saliency maps for the ViT Pokémon classifier.

- grad_cam(): Grad-CAM adapted to the Vision Transformer
- occlusion(): hide image regions and measure how much the class probability drops
- agreement(): rank correlation between both maps (do the two methods agree?)

All functions return plain arrays / dicts (no plotting), so a dashboard can reuse them.
Plots are in src/visualisation.py.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PATCH_SIZE = 16  # ViT-base/16: a 224 x 224 input is split into 14 x 14 patches


# --- Helpers -----------------------------------------------------------------------


def load_image(image):
    """PIL RGB image from a path or a PIL image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    return image.convert("RGB")


def preprocess(image, image_processor, device="cpu"):
    """(PIL image, model input of shape (1, 3, 224, 224))."""
    img = load_image(image)
    pixels = image_processor(images=img, return_tensors="pt")["pixel_values"]
    return img, pixels.to(device)


def encoder_blocks(model):
    """The 12 transformer blocks (attribute name differs between transformers versions)."""
    vit = model.vit
    return vit.layers if hasattr(vit, "layers") else vit.encoder.layer


def top_k(model, pixels, k=5):
    """Top-k predicted classes as a list of (label, probability)."""
    with torch.no_grad():
        probs = model(pixel_values=pixels).logits.softmax(-1)[0]
    values, ids = probs.topk(k)
    return [(model.config.id2label[i], v) for i, v in zip(ids.tolist(), values.tolist())]


def _class_id(model, target, logits):
    """Target class id: top-1 if target is None, else a label or an id."""
    if target is None:
        return int(logits.argmax(-1))
    if isinstance(target, str):
        return int(model.config.label2id[target])
    return int(target)


def _to_image_size(grid, img):
    """Upsample a 2D grid (covering the whole 224 x 224 input) to the original image size."""
    grid = torch.as_tensor(grid, dtype=torch.float32)[None, None]
    resized = F.interpolate(grid, size=(img.height, img.width), mode="bilinear", align_corners=False)
    return resized[0, 0].numpy()


# --- Grad-CAM ----------------------------------------------------------------------


def grad_cam(
    model, image_processor, image, target=None, layer=-3, weighting="token", device="cpu"
):
    """
    Grad-CAM for a ViT: which image regions increase the target class's score.

    Activations: output of layernorm_before of a transformer block, patch tokens only
    (the CLS token is dropped), reshaped to the 14 x 14 patch grid. Gradients are taken
    w.r.t. the target logit (not the probability, which saturates at high confidence).
    The ViT image processor resizes the whole image to 224 x 224 (no crop), so the grid
    covers the whole image and can be stretched back to it.

    layer: block index, default -3 (block 10 of 12). In the last block a few background
           tokens with very large activations dominate the map (a known ViT artefact).
    weighting: "token" (default): gradient x activation summed per patch;
               "channel_mean": classic Grad-CAM, one weight per channel (mean gradient).
    On the gallery, token weighting at block 10 agrees better with occlusion than classic
    Grad-CAM on the last block (median Spearman 0.42 vs. 0.25). Comparing all 12 blocks
    (src/explain_layers.py), blocks 3-11 agree similarly (block 8 slightly highest, 0.52);
    the first blocks and the last block are clearly worse. Block 10 stays the default because
    "this looks like that" matches meaningful parts there.

    target: None (top-1 class), a Pokémon name or a class id
    Returns a dict with "map" (image height x width, values in [0, 1]), "grid" (14 x 14,
    unnormalized), "label", "probability", "layer" and "weighting".
    """
    if weighting not in ("token", "channel_mean"):
        raise ValueError(f"Unknown weighting {weighting!r}")
    img, pixels = preprocess(image, image_processor, device)
    # The input requires a gradient, so the hooked activation gets one even if the model's
    # weights are frozen (model.requires_grad_(False) saves ≈ 0.9 GB peak memory).
    pixels.requires_grad_(True)
    norm = encoder_blocks(model)[layer].layernorm_before
    saved = {}

    def hook(_module, _inputs, output):  # must return None, or it replaces the output
        saved["activations"] = output
        output.register_hook(lambda grad: saved.__setitem__("gradients", grad))

    handle = norm.register_forward_hook(hook)
    try:
        model.zero_grad()
        logits = model(pixel_values=pixels).logits[0]
        class_id = _class_id(model, target, logits)
        logits[class_id].backward()
    finally:
        handle.remove()

    activations = saved["activations"][0, 1:].detach()  # (196, 768), without CLS
    gradients = saved["gradients"][0, 1:]
    if weighting == "token":
        cam = torch.relu((activations * gradients).sum(dim=-1))
    else:
        weights = gradients.mean(dim=0)  # importance of each of the 768 channels
        cam = torch.relu(activations @ weights)
    side = int(np.sqrt(len(cam)))
    grid = cam.reshape(side, side).cpu().numpy()

    heatmap = _to_image_size(grid, img)
    heatmap = heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
    return {
        "map": np.clip(heatmap, 0, 1),
        "grid": grid,
        "label": model.config.id2label[class_id],
        "probability": float(logits.detach().softmax(-1)[class_id]),
        "layer": layer,
        "weighting": weighting,
    }


# --- Occlusion ---------------------------------------------------------------------


def occlusion(
    model,
    image_processor,
    image,
    target=None,
    size=64,
    stride=32,
    fill="mean",
    score="log_probability",
    batch_size=32,
    device="cpu",
):
    """
    Hide one square region of the (224 x 224) model input at a time and record how much
    the target class score drops. A large drop = the region was important.

    size, stride: region size and step in input pixels (default 64 / 32: 6 x 6 positions).
                  With 32 px regions hardly any single region changes the prediction:
                  the evidence is spread over the animal.
    fill: "mean" (the image's average colour, default), "white" or "black". White is not
          the default: Pokémon images have white backgrounds, so white patches could
          themselves make an image look more like a Pokémon.
    score: "log_probability" (default) or "probability". At high confidence the
           probability saturates (0.994 stays ~0.99 whatever is hidden), the log-probability
           still shows which regions the decision depends on.
    Returns a dict with "grid" (score drop per position), "map" (drop stretched to the
    image size), "probability" (unoccluded), "label" and the settings.
    """
    if score not in ("log_probability", "probability"):
        raise ValueError(f"Unknown score {score!r}")
    img, pixels = preprocess(image, image_processor, device)
    with torch.no_grad():
        logits = model(pixel_values=pixels).logits[0]
    class_id = _class_id(model, target, logits)

    def class_score(batch_logits):
        log_probs = batch_logits.log_softmax(-1)[..., class_id]
        return log_probs if score == "log_probability" else log_probs.exp()

    base = float(class_score(logits))

    mean = torch.tensor(image_processor.image_mean, device=device).view(3, 1, 1)
    std = torch.tensor(image_processor.image_std, device=device).view(3, 1, 1)
    if fill == "mean":
        fill_value = pixels[0].mean(dim=(1, 2), keepdim=True)
    elif fill in ("white", "black"):
        fill_value = ((1.0 if fill == "white" else 0.0) - mean) / std
    else:
        raise ValueError(f"Unknown fill {fill!r}, expected 'mean', 'white' or 'black'")

    side = pixels.shape[-1]
    starts = list(range(0, side - size + 1, stride))
    positions = [(y, x) for y in starts for x in starts]
    drops = []
    with torch.no_grad():
        for i in range(0, len(positions), batch_size):
            batch = pixels.repeat(len(positions[i : i + batch_size]), 1, 1, 1)
            for b, (y, x) in enumerate(positions[i : i + batch_size]):
                batch[b, :, y : y + size, x : x + size] = fill_value
            drops.extend((base - class_score(model(pixel_values=batch).logits)).tolist())

    grid = np.array(drops, dtype=np.float32).reshape(len(starts), len(starts))
    return {
        "grid": grid,
        "map": _to_image_size(grid, img),
        "probability": float(logits.softmax(-1)[class_id]),
        "label": model.config.id2label[class_id],
        "size": size,
        "stride": stride,
        "fill": fill,
        "score": score,
    }


# --- Agreement ---------------------------------------------------------------------


def _ranks(values):
    return np.argsort(np.argsort(values)).astype(np.float64)


def agreement(cam_result, occlusion_result, input_size=224):
    """
    Spearman rank correlation between the occlusion grid and the Grad-CAM grid averaged
    over the same regions (1 = both methods rank the regions identically).
    """
    size, stride = occlusion_result["size"], occlusion_result["stride"]
    cam = torch.as_tensor(cam_result["grid"], dtype=torch.float32)[None, None]
    cam = F.interpolate(cam, size=(input_size, input_size), mode="nearest")
    pooled = F.avg_pool2d(cam, kernel_size=size, stride=stride)[0, 0].numpy()
    a, b = pooled.ravel(), occlusion_result["grid"].ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])
