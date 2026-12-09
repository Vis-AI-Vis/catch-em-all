# Design

## Context

- Model: `ViTForImageClassification` (ViT-base/16, 224 px input, 12 encoder layers, 768-dim tokens). An image becomes 196 patch tokens (14 × 14 grid) plus a CLS token; the classifier reads the final-layernormed CLS token.
- Model loading, device selection and preprocessing exist in `src/pokemon_classifier.py` (`load_model`, `device`); MPS is available on the development machine.
- The Pokémon dataset has 2,504 images over 898 classes (~2–6 per class).
- Input images come from the representative gallery (change `add-representative-gallery`) or any file.
- The existing prediction cache is keyed by dataset name only (see CLAUDE.md); new caches must not repeat that.

## Goals / Non-Goals

**Goals:**
- Compute functions return plain arrays/data, with no plotting, so a dashboard can reuse them.
- Each explanation for one image finishes within a few seconds on the development machine.

**Non-Goals:**
- No dashboard or interactive widgets (later change).
- No layer-wise analysis beyond the selectable neighbour layer.
- No generated text explanations.

## Decisions

1. **Own PyTorch hooks, no explainability library.** Grad-CAM for ViT needs a few lines (forward hook + gradient on one layer, reshape tokens to 14 × 14). This avoids a dependency and keeps the method transparent for the report. Alternative: `pytorch-grad-cam` / `captum`. These are well tested, but they add wrappers around HF ViTs and hide the token reshaping we want to explain.

2. **Grad-CAM: `layernorm_before` output of block 10 of 12, token-wise weighting, patch tokens only.** *(Revised during implementation; originally planned: block 12 with classic channel-mean weighting.)* On block 12, a few background tokens with very large activations dominate the map (e.g. the bison's map sat almost entirely in one background corner). On the gallery, we compared the agreement with occlusion (median Spearman over 25 images): classic weighting on block 12 scored 0.25, token-wise weighting (gradient × activation summed per patch) on block 12 scored 0.30, and token-wise on block 10 scored **0.42**. Classic weighting and any block remain available as parameters. Gradients are taken w.r.t. the target **logit**, not the softmax probability, to avoid saturation at high confidence. The 14 × 14 map is upsampled to image size with bilinear interpolation.

3. **Occlusion defaults: 64 px squares, stride 32 (6 × 6 positions), fill = per-channel mean of the image, score = drop in log-probability; forward passes batched.** *(Revised during implementation; originally planned: 32 px / stride 16 and probability drop.)* At 99 % confidence, hiding a 32 px square changed the probability by at most 0.006. The probability saturates, and the evidence is spread over the animal. Log-probability still accounts for the competing classes but does not saturate; probability remains a `score` option. A **white** fill is offered but is not the default: Pokémon images have white backgrounds. The comparison confirmed the concern: on the background-removed Highland cattle, hiding the fur with white costs much less confidence (0.17) than with grey (0.63).

4. **Agreement metric: Spearman rank correlation** between the occlusion map and the Grad-CAM map average-pooled to the occlusion grid.

5. **Image representation for neighbours: CLS token after the final layernorm (the classifier's input), cosine similarity.** Other layers use that layer's CLS token. Alternative: mean of the patch tokens, which is possible later via the same parameter.

6. **Cache: `predictions/embeddings/{model_slug}/{dataset}_layer{L}.npy` plus a path-index CSV.** The model slug is part of the path, so base-model embeddings can never be confused with fine-tuned ones. 2,504 × 768 float32 ≈ 7.7 MB per layer.

7. **"This looks like that" without a global patch index.** Storing all patch tokens (2,504 × 196 × 768) would take ~1.5 GB. Instead, region matches search the patches of a candidate set computed on the fly: the k nearest-neighbour images plus all images of the top-3 predicted classes (~20–30 images, a single forward pass). A region in the query is a patch token at **block 10** (the default region is the Grad-CAM argmax); similarity is cosine between patch tokens. White background patches of the Pokémon images are skipped. *(Revised during implementation; originally planned: block 12 without background filter.)* On block 12, many matches landed on white background or arbitrary body parts. On block 10, which is also the Grad-CAM block, a Highland cattle's horn tip is matched to horns and tusks of Bouffalant, Tauros and Mamoswine. Alternative: a full index in float16 (~750 MB). It searches more broadly, but costs too much disk and time for fast iteration.

8. **Module layout:** `src/explain_saliency.py` (Grad-CAM, occlusion, agreement), `src/explain_examples.py` (embeddings and cache, neighbours, region matches, and `explain_image()`, which computes everything for one image), with plotting in `src/visualisation.py`. The notebook only calls these.

9. **Device: CPU.** One forward pass of 32 images takes ≈ 0.8 s on the development machine; MPS was not needed.

## Risks / Trade-offs

- [ViT Grad-CAM maps are coarse (14 × 14) and can be noisy] → Occlusion as an independent check; report the agreement score.
- [Occlusion fill colour biases the result (white = Pokémon background)] → Mean fill by default; white as an explicit comparison.
- [Few Pokémon images per class limit neighbours, and the neighbours may just be the predicted class] → Show the classes of the neighbours explicitly; with k ≥ 5, neighbours from other classes become visible.
- [Region matches limited to the candidate set may miss better matches elsewhere] → The candidate set is documented in the view; a full index stays an option.
- [Log-probability changes for classes at ≈ 0 % probability are mostly noise] → Explain only classes the model actually considers; noted next to the triplet plots.
- [Moderate agreement between Grad-CAM and occlusion (median ≈ 0.4)] → Present the maps as indications, show both side by side with the agreement score.
