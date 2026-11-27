# Tasks

Prerequisite: change `add-representative-gallery` is implemented (gallery manifest and `GalleryDataset` available).

## 1. Where: Grad-CAM

- [ ] 1.1 Create `src/explain_saliency.py` with Grad-CAM (hook on `layernorm_before` of the last block, logit gradient, patch tokens → 14 × 14 → upsampled, normalized to [0, 1]); verify on a Pokémon control image that the map has image size, values in [0, 1], and highlights the Pokémon rather than the white background
- [ ] 1.2 Support an arbitrary target class (default top-1, returns class and probability); verify on one confident-mistake image that the maps for the top-1 and top-2 classes differ
- [ ] 1.3 Add the overlay plot (semi-transparent heatmap, plain-language colour legend, title with method/class/probability) to `src/visualisation.py`; verify visually in the notebook on 3 gallery images

## 2. Where: patch occlusion

- [ ] 2.1 Implement batched occlusion (configurable region size, stride, fill; default 32/16/mean) returning probability drop and unoccluded probability; verify it runs in a few seconds per image and that hiding the animal's head of a cattle → Bouffalant image reduces the probability
- [ ] 2.2 Implement the Spearman agreement score between occlusion and pooled Grad-CAM; verify it is reported for all gallery images and inspect images with low agreement
- [ ] 2.3 Compare mean vs. white fill on the style triplets; verify the plot shows both fills side by side and note the observation in the notebook

## 3. What: nearest Pokémon neighbours

- [ ] 3.1 Create `src/explain_examples.py` with embedding extraction (CLS token per layer) and the cache under `predictions/embeddings/{model_slug}/`; verify that a second run loads from disk and the file path contains the model slug
- [ ] 3.2 Implement k-nearest neighbours (cosine, selectable layer, excludes the query itself); verify that a Pokémon control image's neighbours are mostly from its own class
- [ ] 3.3 Show neighbours for the confident mistakes in the notebook; verify visually, and note whether the neighbours come from the predicted class or from other classes

## 4. What: "this looks like that"

- [ ] 4.1 Implement region matches on the candidate set (k neighbours + top-3 class images; patch-token cosine; default region = Grad-CAM argmax); verify that matches are returned with image, class, location and score
- [ ] 4.2 Plot query region and matched regions outlined side by side; verify visually on cattle → Bouffalant and antelope → Sawsbuck examples

## 5. Combined view and first findings

- [ ] 5.1 Build the combined explanation view (input, top-k, Grad-CAM, occlusion, neighbours, region matches, gallery category); verify it renders for a gallery image and for an arbitrary image file
- [ ] 5.2 Run the view over the whole gallery and write a short findings section in the notebook (incl. texture vs. shape on the style triplets); verify the user has reviewed the findings
- [ ] 5.3 Update `CLAUDE.md` (new modules, embeddings cache) and add an entry to `docs/ai-interaction-log.md`; verify both mention the embeddings cache path
