# Final Presentation: Context, Structure and Agent Brief

> **Purpose.** One self-contained source for building the first draft of the final PowerPoint. It follows the official outline in [FINAL_PRESENTATION.md](FINAL_PRESENTATION.md):
> 1. Problem context
> 2. Questions and expectations
> 3. Visual investigation and findings
> 4. AI reflection
>
> Hand this file, `FINAL_PRESENTATION.md` and the image files from section 7 to the slide-building agent. Section 8 has a ready-to-paste brief.
>
> **Two pairs in Phase II:** the **AI pair** (Claude Code + OpenSpec) and the **human-only pair**. This file fully describes Phase I and the AI pair. Everything still missing, especially the human-only pair's work, is marked `[[PLACEHOLDER: …]]`. These must stay visible as placeholder boxes on the slides and must never be filled with invented content.

---

## 0. Course requirements (from FINAL_PRESENTATION.md, short)

- **Clean slides with visuals that carry a message**: icons and visualisations, no stock photos. No text blocks. **One takeaway line per slide.**
- **Respect the time limit on Moodle:** `[[PLACEHOLDER: minutes]]`. Running short or long affects the grade.
- **Show findings directly on the visualisations**, with annotations, arrows and highlighted values. A visualisation without a finding counts only if it is explicitly presented as a *failed design* with the reason it failed.
- **Be selective:** every figure needs a distinct role. Redundancy is only OK for comparison or robustness (e.g. Grad-CAM vs. occlusion disagreement).
- Each pair implements **at least two Phase II visualisation techniques**. Not all of them have to be shown.
- **The presentation must be self-contained.** Extra material can go into `suppl.md` in the repo root, which can earn bonus points if it is good; weak content there costs points.
- **Required everywhere:** say whether the two pairs pursued the same or different directions (sections 2 and 3, findings, AI reflection).

---

## 1. Problem context

**Title idea:** "Catch 'em all: why does a Pokémon classifier think a cow is Bouffalant?"
**Team:** Vis-AI-Vis (Christopher Fichtel, Thomas Hartmann, Tianxiang Guo, Muhid Syed Muhammad). AI pair: `[[PLACEHOLDER: names]]` · Human-only pair: `[[PLACEHOLDER: names]]`

| Outline item | Content |
|---|---|
| **1.1 Dataset and task** | Image classification into 1025 Pokémon classes. In-distribution: Kaggle Pokémon images (hlrhegemony), ~2,500 images with ~2–6 per class and white backgrounds. We study **out-of-distribution (OOD)** inputs: real animal photos from *Animals* (5,400 photos, 90 classes) and *AM-2k* (2,000 photos, 20 classes). AM-2k comes in 3 versions of the **same photo**: original, background removed (white), cartoonized. |
| **Input → output example** | Highland cattle photo → **"Bouffalant, 97 %"**, next to a Pokémon image of Bouffalant → "Bouffalant, 99.9 %". Files: `assets/dashboard/gallery/T1__am2k_original__cattle__m_33868b43.jpg`, `images/phaseII_representatives/pokemon_control/pokemon__Bouffalant__0.jpg` |
| **1.2 Model** | Vision Transformer (ViT-base/16, `skshmjn/Pokemon-classifier-gen9-1025`). It splits the 224 px image into 196 patches (14 × 14) plus a CLS token and passes them through 12 transformer blocks; the classifier reads the final CLS token. Pretrained on ImageNet-21k, fine-tuned on Pokémon, used without retraining. |
| **1.3 Special notes** | **Closed-set:** the model *must* answer with a Pokémon, even for a cow. Many Pokémon are designed after real animals, so some "mistakes" are look-alikes. Measures: confidence = top-1 probability; normalised entropy = H(p)/log 1025, from 0 (sure) to 1 (no idea). "Confident" means > 0.70 in Phase I and > 0.50 in Phase II (more examples). |

---

## 2. Questions and expectations

### Phase I (no AI, whole team)

- **RQ1:** How confident is the model on Pokémon vs. real animals? *Expectation:* overconfident on OOD.
- **RQ2:** Which animals are confidently confused with which Pokémon, and what do they have in common?
- **RQ3:** Does the background matter? *Expectation:* the white Pokémon background is a shortcut, so removing the animal photo's background should increase mistakes.
- **RQ4:** Does a cartoon style make animals look more like Pokémon? *Expectation:* yes, higher confidence.
- *Motivation:* softmax classifiers are known to be overconfident on OOD data, and Pokémon are designed after animals, so this is a natural stress test.

### Phase II: motivated by what Phase I left open

Phase I showed **that** a few animals are confidently mistaken. Cartoonizing removes cattle → Bouffalant (37 → 4) but keeps antelope → Sawsbuck (15). It could not show **why**.

**AI pair:**
- **Where** does the model look when it makes the mistake?
- **What** does it consider the photo similar to, inside its representation?
- *Hypothesis (texture vs. shape):* cattle → Bouffalant relies on fur **texture**, antelope → Sawsbuck on **shape** (horns, silhouette).
- Goal: an explorable explanation that lets a non-expert upload a photo and see why.

**Human-only pair:** `[[PLACEHOLDER: questions / expectations and motivation]]`

**Same or different directions?** `[[PLACEHOLDER: e.g. both explain the confident tail, but with different methods / the human-only pair focuses on … ]]`

---

## 3. Visual investigation and findings

### 3.1 Phase I investigation (data and derived attributes)

- **Data and derived attributes:**
  - softmax confidence and normalised entropy per image, on 5 datasets (~11,400 images);
  - **perturbations of the same photo**: background removal using the AM-2k masks, and a cartoon filter (OpenCV: bilateral smoothing, 6-colour k-means, saturation, outlines);
  - the confident animal → Pokémon pairs.
- **Visualisations:**
  - confidence-vs-entropy scatter (one point per image; Pokémon in the corner with high confidence and low entropy, animals spread elsewhere);
  - grids of the most confident animals next to their predicted Pokémon;
  - confusion matrices (animal × predicted Pokémon) for the confident predictions, with and without background and cartoonized.
- **Phase I findings:**
  1. Pokémon: 97.9 % accuracy, median confidence 0.99.
  2. Animals: median confidence ≈ 0.11, entropy ≈ 0.70. *The OOD-overconfidence expectation was mostly contradicted.*
  3. **But 3–5 % are confident mistakes, concentrated in a few plausible pairs:** bison/cattle → Bouffalant, pigeon → Unfezant, antelope → Sawsbuck, flamingo → Flamigo, cat → Mightyena, zebra → Zebstrika.
  4. Background removal barely changes *how many* photos are confident (74 → 65) but changes *which* Pokémon is predicted. *RQ3 expectation contradicted.*
  5. Cartoonizing lowers entropy slightly (64 % of photos, p < 10⁻³⁰), but there are *fewer* confident mistakes (65 → 50). *RQ4 expectation contradicted.*

### 3.2 Phase II investigation, AI pair

**Internal model information used and how it was extracted (own PyTorch hooks, no XAI library):**

| Information | Extraction | Used for |
|---|---|---|
| Patch-token activations and gradients at block 10 | forward hook + backprop of the target **logit** | Grad-CAM |
| Output log-probabilities under masking | 6 × 6 grid of 64 px squares, mean fill, batched forward passes | occlusion |
| CLS embedding per layer (1–12) for all ~2,500 Pokémon images | one pass, cached per model | nearest neighbours, layer slider |
| Patch tokens at block 10 | on the fly, for the candidate Pokémon | "this looks like that" region matches |
| Activations and gradients of **all 12 blocks** | one backward pass (≈ 0.1 s) | Grad-CAM per block, agreement with occlusion per block |
| Patch-token norms per layer (max / median) | hidden states of one forward pass | "outlier token" profile |
| CLS embedding of the query at every layer vs. the Pokémon bank | one forward pass | nearest Pokémon per layer, "stable from layer N" |

**Visualisation techniques (5 implemented):**
1. **Grad-CAM** heatmap ("where it looks").
2. **Occlusion** heatmap ("where hiding hurts"), with the Spearman agreement between the two maps.
3. **Nearest Pokémon neighbours** (image strip with cosine similarity).
4. **"This looks like that"** region matches (outlined patch in the photo ↔ outlined patches in Pokémon images).
5. **Layer analysis ("Inside the model"):** a strip of Grad-CAM maps for all 12 blocks; a per-block agreement chart (current image vs. the gallery's median and middle half); an outlier-token profile; and the nearest Pokémon at each layer, showing from which layer on the answer is fixed.

All of them are combined into one explanation view per image (notebook figures) and in an interactive **Streamlit dashboard**, the explorable explanation (see 3.2a).

**Data processing:** a curated **gallery of 25 images** (`data/phaseII_representatives.csv`, with the reason for each choice):
- 7 confident mistakes;
- 3 **style triplets**, each the same photo in 3 versions: T1 Highland cattle, T2 cat, T3 antelope;
- 3 properly uncertain animals;
- 6 Pokémon controls.

The style triplets make shape and texture separable: cartoonizing removes texture but keeps the shape.

**Why these designs fit:**
- Heatmaps answer "where" at a glance.
- Neighbours and region matches answer "what" *by example*, which non-experts understand without knowing the internals.
- Showing two saliency methods side by side reveals when they disagree, rather than pretending to be certain.

**How the visualisations evolved, including failed designs (good material for the "did not work" question):**

| First design | Why it failed | Fix |
|---|---|---|
| Classic Grad-CAM on the last block | marked mostly background (the bison map sat in one background corner); agreement with occlusion only 0.25 | **token-wise weighting at block 10** → agreement 0.42 |
| Claim "block 10 agrees best" (only 5 blocks had been compared) | the full comparison of all 12 blocks showed that blocks 3–11 agree similarly (median: block 8 0.52, block 10 0.42, overlapping spreads); only the first blocks and block 12 (0.30) are clearly worse | claim corrected everywhere; block 10 kept as the default because region matches are meaningful there (horn ↔ horn); **block selector** added to the dashboard |
| Nearest Pokémon at layers 1–2 ("Layer 1: Bouffalant 1.00") | in early layers *every* Pokémon is ≈ 0.99 similar, so the "nearest" one is chance | such layers are greyed out as "all Pokémon look alike here" (gap to the median < 0.02) |
| Occlusion with the probability drop, 32 px squares | probability saturates at 99 %: maximum drop 0.006, so a flat map | **log-probability**, 64 px squares |
| White occlusion fill | not neutral, since Pokémon images *have* white backgrounds: hiding the fur costs 0.17 with white vs. 0.63 with grey | mean-colour fill |
| Region matches on block 12 | matches landed on white background or arbitrary parts | block 10 + skip background patches → horn ↔ horn |
| Combined figures inside the notebook | notebook grew to 44 MB | figures saved to `output/phase2_explanations/` |
| Grad-CAM and occlusion images not side by side in the dashboard (the block slider pushed one down); cut-off title (user feedback) | layout depended on the panel's text length | three full-width rows: texts, then sliders, then images |

### 3.2a Explorable explanation: the dashboard (AI pair, done)

**What it is:**
- A Streamlit web app (`dashboard.py`, started with `streamlit run dashboard.py`; deployment steps in `docs/dashboard.md`).
- It lets someone without an ML background explore *why* the model calls an animal a Pokémon: pick one of the 25 gallery examples (each with the reason it was chosen) or **upload your own photo**.
- It runs without local setup:
  - the model is downloaded from Hugging Face;
  - the Pokémon images are downloaded from Kaggle at runtime (no artwork in the repo);
  - only derived data is committed (Pokémon representations of all 12 layers in float16, plus a 1 KB gallery reference for the layer charts).
- It is ready for Streamlit Community Cloud.
- Measured: an upload takes ≈ 3–3.5 s with all tabs; peak memory is ≈ 1.9 GB (the cloud limit still needs checking).

Live URL: `[[PLACEHOLDER: Streamlit Cloud URL, or "local demo"]]`

**It has 4 tabs.**

**Tab 1, "🔍 Explanation"** (from top to bottom):

| Panel | What the viewer sees | Interaction |
|---|---|---|
| Your image | the photo; for gallery examples, the category and true animal | gallery picker / upload |
| Similarity to the nearest real Pokémon | one big number (0–1) + the nearest Pokémon, read in plain language against reference values (real Pokémon ≈ 0.9, confidently mistaken animals ≈ 0.75, unsure animals ≈ 0.3) | — |
| The model's top guesses | bar chart of the top 5; reminds viewers that the model *always* answers with a Pokémon | radio button **"Which guess should we explain?"** with a **picture of the selected Pokémon** next to it ("does the guess make sense?"; a note if the dataset has no image, e.g. Wyrdeer). All panels below follow this choice. |
| Where it looks / Where hiding hurts | Grad-CAM and occlusion heatmaps side by side + **agreement score** for the chosen block | **block selector 1–12** (default 10) and a heatmap-strength slider |
| Most similar Pokémon images | the 5 nearest Pokémon images with similarity | **layer slider 1–12**, with a plain-language note on early, middle and late layers; layers 1–2 are flagged as close to chance |
| This looks like that | green square = the most important spot in the photo, next to the most similar spots in Pokémon images (e.g. cow horn ↔ Bouffalant horn) | follows the chosen guess |

**Tab 2, "🎨 Same photo, 3 versions"** (style triplets):
- Original, background-removed and cartoonized side by side. Each column shows the top guess, Grad-CAM for the same Pokémon, and the 3 nearest Pokémon images.
- Rule stated in the caption: *"If the answer survives cartoonizing, the model relies on shape; if it disappears, it relied on texture."*
- T1 (cattle) and T3 (antelope) show both cases live.

**Tab 3, "🧠 Inside the model": how does the answer form?** (for the current image and the selected guess)
1. **How the model works:** a diagram of the image → 196 patches → blocks 1–12 → summary (CLS) → 1,025 Pokémon, with short texts on what early, middle and late blocks typically do (stated as the usual picture, not a rule).
2. **Where each block looks:** Grad-CAM for all 12 blocks in one strip, with block 10 framed.
3. **Which block gives the most trustworthy map?**
   - Agreement with occlusion per block: the current image vs. the gallery median and middle half. The honest reading: blocks 3–11 are similar, block 8 is slightly highest, the first blocks and block 12 are worse. Agreement shows where the *explanation* is trustworthy, not where the model decides.
   - The outlier-token profile: a few patches reach up to ~35× a typical patch's value, strongest in layers 6–8. Such outlier tokens are a known ViT effect and may contribute to noisy maps in some blocks; we measured them, but did not prove that they cause the noise.
4. **"When does it become <Pokémon>?":** the nearest Pokémon image at each layer, with "from layer N on it is already <prediction>" highlighted.

**Tab 4, "ℹ️ About / data sources":** how each method works (one line each), and credits for the Kaggle Pokémon dataset, the Animals dataset, AM-2k, the model, and © Nintendo / Creatures / Game Freak.

**Design choices worth mentioning:**
- Every panel has a plain-language caption.
- The same colours as the notebook figures.
- Results are cached per image and per block, so the sliders react instantly.
- Honest caveats are shown in the app itself (block choice, chance-level early layers).

### 3.3 Phase II investigation, human-only pair

- Internal model information + extraction: `[[PLACEHOLDER]]`
- Visualisation techniques (≥ 2): `[[PLACEHOLDER]]`
- Data processing: `[[PLACEHOLDER]]`
- Why these designs fit: `[[PLACEHOLDER]]`
- Evolution / failed designs: `[[PLACEHOLDER]]`

**Same or different directions?** `[[PLACEHOLDER]]`

### 3.4 Findings, AI pair (show them *on* the figures)

1. **Confident mistakes really land in a Pokémon cluster.** Cosine similarity to the nearest Pokémon is **0.73** for confident mistakes, 0.91 for Pokémon images and 0.31 for uncertain animals. *Visual:* neighbour strips plus a small bar chart of the three values.
2. **"Wrong label, right family."** Bison → Bouffalant/Tauros, reindeer → Stantler (which Wyrdeer evolves from), deer → Stantler. Many "mistakes" are the Pokémon designed after that animal. *Visual:* neighbour strip for bison / reindeer.
3. **Texture vs. shape: expectation confirmed.**
   - Highland cattle → Bouffalant depends on fur **texture**: after cartoonizing, confidence drops from 0.96 to 0.06 and the bovine neighbours disappear.
   - Antelope → Sawsbuck depends on **shape**: Sawsbuck stays in all 3 styles (0.86 / 0.85 / 0.92), and so do its neighbours.
   - *Visual:* a 2 × 3 grid (T1 and T3 × 3 styles) with Grad-CAM and the top neighbour, annotated with the confidence.
4. **The horn is the evidence.** The Highland cattle's horn tip is matched to the horns and tusks of Bouffalant, Tauros and Mamoswine. *Visual:* region-match panel with outlines.
5. **Robust on real Pokémon:** hiding one region barely changes the prediction, because the evidence is spread over the whole character.
6. **The Pokémon answer forms late.** These numbers were checked on the gallery with the dashboard's code; the dashboard's "Inside the model" tab shows the same.
   - The confident mistakes are fixed from **layer 7–11** on: antelope (Animals) 7, bison 8, zebra 9, pigeon 10, Highland cattle 11.
   - **Properly uncertain animals never settle** (koala, donkey, chimpanzee), and neither do the **cartoonized cattle and cat**, which lose their mistake.
   - Layers 1–2 carry no class information: every Pokémon is ≈ 0.99 similar there.
   - *Visual:* the nearest-per-layer strip for T1 cattle (original vs. cartoonized).
7. **Caveat:** Grad-CAM and occlusion agree only moderately (median Spearman ≈ 0.4–0.5 for blocks 3–11), so the maps are indications, not proof. This disagreement is a legitimate "robustness" comparison to show. Block 10 is our default for the region matches, not a proven decision layer.

**Expectations confirmed vs. contradicted:**
- Texture/shape split: confirmed.
- "Confident mistake = model error": partly contradicted, since many are plausible look-alikes.

### 3.5 Findings, human-only pair, and comparison

- Findings: `[[PLACEHOLDER]]`
- Visual evidence: `[[PLACEHOLDER]]`
- **Similarities / differences between the pairs:** `[[PLACEHOLDER: e.g. do both pairs find the horns/fur? Did one pair find something the other missed?]]`

---

## 4. AI reflection

Pre-filled from `docs/ai-interaction-log.md` and the OpenSpec changes. The human-only side is a placeholder.

### 4.1 Questions and directions
- **a. Did AI suggest directions the human-only pair did not consider?**
  - AI proposed the where / what / how framework.
  - It read the texture-vs-shape hypothesis out of the Phase I numbers (cattle 37 → 4 vs. antelope 14 → 15 after cartoonizing).
  - It suggested style triplets as a controlled comparison and lowering the threshold to 0.5 (514 vs. 252 images).
  - Human-only pair's comparison: `[[PLACEHOLDER]]`
- **b. Directions the AI pair overlooked:** `[[PLACEHOLDER: from the human-only pair]]`. Known open items on the AI side: the layer-wise "how" is covered by the layer view (Grad-CAM per block, nearest Pokémon per layer), but linear probes, the base-ViT comparison and fine-tuning a comparison model were not done.

### 4.2 Visualisation designs
- **a. AI facilitated alternatives / implementation / refinement:**
  - The AI compared Grad-CAM variants quantitatively, using agreement with occlusion across 25 images, instead of picking one by eye.
  - It wrote its own hooks so the method stays transparent.
  - It built a reusable compute/plot split that the dashboard could reuse directly.
- **b. Inappropriate suggestions / implementation issues from AI:**
  - The first planned designs failed (see the table in 3.2): block-12 Grad-CAM, probability occlusion, white fill as an option, block-12 region matches.
  - A test hook returned a value and silently broke the forward pass.
  - A wrong grid size appeared in a docstring.
  - The notebook was bloated to 44 MB.
  - The first OpenSpec config was over-engineered and rejected.
  - The agent's first memory measurement (2.1 GB) was distorted because the test process loaded the model twice. It re-measured in a clean process: 1.9 GB.

### 4.3 Findings
- **a. Findings one pair missed:** `[[PLACEHOLDER]]`
- **b. Did AI contribute to misinterpretations?**
  - The category name "confident mistake", proposed by the AI, framed look-alikes as errors. A human pointed out that Stantler *is* a deer Pokémon, which changed the framing.
  - **Overclaim, later corrected:** "block 10 agrees best with occlusion" was based on only 5 blocks. Comparing all 12 blocks showed that blocks 3–11 are similar. The agent stopped, the user decided (keep block 10, correct the claim, add a block selector), and the claim was fixed in the notebook, `CLAUDE.md` and the code. This is a good example of why AI claims need checking.
  - A misleading display: "Layer 1: Bouffalant 1.00" looked like an early decision, but it is chance. The early layers are now greyed out.
  - `[[PLACEHOLDER: anything else]]`

### 4.4 Collaboration with the AI (main reflection, must be discussed)
- **a. Most helpful:**
  - quickly turning a vague idea into a plan (OpenSpec proposal, spec, design, tasks);
  - implementation and boilerplate (hooks, caching, Streamlit);
  - systematic tests of design variants;
  - spotting pitfalls (cache keyed only by dataset name, white fill, repo size, copyright of the Pokémon artwork).
- **Least helpful:**
  - judging what is visually meaningful without being shown;
  - working on notebooks that are open in VS Code at the same time: VS Code overwrote the agent's cells.
- **b. Human intervention mattered for:**
  - "explore before propose";
  - curating the gallery images by eye;
  - reframing the "mistakes";
  - choosing the focus;
  - the better idea of downloading the Pokémon images from Kaggle at runtime instead of committing them;
  - UI feedback on the dashboard: a picture of the selected guess, side-by-side heatmaps, a block selector;
  - deciding what goes on the slides.
- **c. Evolution and best practices:**
  - persistent context in `CLAUDE.md`;
  - spec-driven changes (explore → propose → apply → archive) with verifiable tasks;
  - an interaction log including dead ends;
  - small, fast iterations with testing on a fixed gallery;
  - never let the agent and the IDE edit the same open notebook;
  - over time, the user granted more autonomy ("run until finished") once the plans were reviewed.
- Personal reflection: `[[PLACEHOLDER: time saved, trust, understanding of the code, what we'd do differently]]`
- **Human-only pair's perspective** (time, difficulty, what they'd have used AI for): `[[PLACEHOLDER]]`

### 4.5 Comparison table (slide 10)

| Aspect | AI pair | Human-only pair |
|---|---|---|
| Questions | where / what / texture vs. shape | `[[PLACEHOLDER]]` |
| Techniques | Grad-CAM, occlusion, neighbours, region matches, layer analysis; combined in a 4-tab Streamlit dashboard (upload, guess selector, block and layer sliders, style-triplet tab, "Inside the model") | `[[PLACEHOLDER]]` |
| Time spent | `[[PLACEHOLDER]]` | `[[PLACEHOLDER]]` |
| Failed designs / corrected claims | 6 + 1 layout issue (see 3.2) | `[[PLACEHOLDER]]` |
| Main finding | cattle = texture, antelope = shape; mistakes are look-alikes | `[[PLACEHOLDER]]` |

---

## 5. Proposed slide structure (11 slides max)

The storyline is **"A cow becomes Bouffalant."** Phase I shows *that* it happens, Phase II shows *why*, the dashboard lets the audience explore it, and the reflection covers working with and without AI. The Highland cattle (T1) is the running example.

To stay concise (11 slides max), each slide combines several outline points into one composed figure. Everything else goes to the appendix or `suppl.md`.

| # | Outline section | Takeaway line (slide title) | Visual |
|---|---|---|---|
| 1 | title + 1.1 | Why does a Pokémon classifier think a cow is Bouffalant? | the hook: Highland cattle → "Bouffalant 97 %" next to the real Bouffalant → "99.9 %"; team names, course |
| 2 | 1 | A closed-set ViT must call every image a Pokémon, even a cow | one strip: datasets (Pokémon / Animals / AM-2k × 3 versions as icons) → ViT schematic (196 patches → 12 blocks → CLS → 1025 classes) → output with confidence and entropy |
| 3 | 2 | Phase I asked *when* it is confidently wrong; Phase II asks *why* | question map: RQ1–4 → Phase I open question (cattle lost after cartoonizing, antelope stays) → AI pair (where / what, texture vs. shape) and human-only pair `[[PLACEHOLDER]]`, labelled same/different direction |
| 4 | 3.1 | The model usually knows it doesn't know, but a few look-alikes fool it | confidence-vs-entropy scatter `[[PLACEHOLDER: export]]` with the confident-mistake corner annotated (3–5 %, top pairs as labels) + small inset: cartoonizing cattle → Bouffalant 37 → 4, antelope → Sawsbuck 14 → 15 |
| 5 | 3.2 / 3.4 | The model sees Bouffalant's horns and fur in the cow | composed T1 figure: Grad-CAM + occlusion (agreement ρ, block 10) → nearest Pokémon (similarity 0.73 vs. 0.91 Pokémon / 0.31 unsure) → horn ↔ horn region match. One line: 4 methods on a curated gallery of 25 images |
| 6 | 3.4 | Fur texture fools it for cattle, shape for antelope | 2 × 3 grid T1 / T3 × 3 styles: Grad-CAM + top neighbour, confidence annotated (0.96 → 0.06 vs. 0.85 → 0.92) |
| 7 | 3.2 (did not work) | Our first heatmaps misled us, and testing on the gallery caught it | 3 before/after pairs, each with a one-line reason: block-12 Grad-CAM stuck on background tokens (agreement with occlusion 0.25 → 0.42 with token-wise weighting); occlusion saturated at 99 % confidence (maximum drop 0.006 → log-probability); white fill is not neutral (0.17 vs. 0.63). Optional 4th: the per-block agreement chart from the dashboard ("block 10 is not uniquely best, so we added a block selector"). `[[PLACEHOLDER: "before" images need to be regenerated]]` |
| 8 | 3.3 / 3.5 | `[[PLACEHOLDER: human-only pair's main takeaway]]` | `[[PLACEHOLDER: human-only pair's key figure]]` + a box with the similarities and differences to the AI pair's findings |
| 9 | 3.2a | Try it yourself: upload any animal and see why it becomes a Pokémon | annotated dashboard screenshot (T1: guesses → heatmaps → neighbours → region match, numbered callouts) + URL / QR `[[PLACEHOLDER: screenshot, URL]]`; inset from the "Inside the model" tab: nearest Pokémon per layer, "the cow becomes Bouffalant from layer 11; the cartoonized cow never settles" (confident mistakes: layers 7–11; uncertain animals: never) `[[PLACEHOLDER: screenshot]]` |
| 10 | 4 | AI sped up planning and testing; humans set the direction | left: comparison table of the two pairs (4.5); right: where AI helped most / least, where humans had to step in ("confident mistake" framing, gallery curation), 3 best practices |
| 11 | conclusion | Take-aways | the take-aways listed below the table, one line on limits (moderate Grad-CAM/occlusion agreement, small curated gallery, hand-made cartoon filter) and future work (linear probes, base-ViT comparison); credits in small print |
| A | appendix / `suppl.md` | — | the cat triplet T2, other gallery examples (pigeon → Unfezant, zebra → Zebstrika), method parameters, credits |

**Take-aways (slide 11, pick 3–4):**
1. The model usually knows it doesn't know. The few confident mistakes are look-alikes, not noise.
2. Those photos really land in a Pokémon cluster inside the model: some through texture (cattle fur), others through shape (antelope horns).
3. The Pokémon answer forms late (layers 7–11), and only for the fooled photos; unsure animals never settle on one Pokémon.
4. Combining where, what, examples and a look inside the layers in an explorable dashboard makes this understandable for non-experts.
5. `[[PLACEHOLDER: optional take-away from the human-only pair / the AI comparison]]`

**Merged or cut from the earlier 17-slide plan:**
- the separate model slide, now part of slide 2;
- the three Phase I slides, now slide 4;
- the gallery, saliency and neighbour slides, now slide 5;
- the separate comparison slide, now on slide 8;
- the layer view ("Inside the model"), now an inset on slide 9 plus the optional chart on slide 7.

**Credits (last slide or appendix):** Pokémon © Nintendo / Game Freak; Kaggle Pokémon image dataset (hlrhegemony); AM-2k (Li et al., IJCV 2021); Animal Image Dataset, 90 classes (Kaggle, iamsouravbanerjee); model skshmjn/Pokemon-classifier-gen9-1025.

**Candidates for `suppl.md`** (not on the slides): all 25 combined views, the remaining style triplet T2 (cat → Mightyena), Grad-CAM variant comparison numbers, the threshold 0.5 vs. 0.7 comparison, the Animals-dataset generalisation.

---

## 6. Status of the AI pair's work (OpenSpec)

| Change | Status | Content |
|---|---|---|
| `add-representative-gallery` | archived 2026-11-27 | tracked CSV manifest + rebuild; 4 categories; threshold 0.5 as a parameter |
| `add-where-and-what-explanations` | archived 2026-11-28 | Grad-CAM, occlusion, neighbours, region matches (own hooks); embeddings cache keyed by model |
| `add-explanation-dashboard` | archived 2026-11-28 (16/16 tasks) | Streamlit app `dashboard.py` (3 tabs: explanation, style triplet, about), asset bundle, Kaggle download at runtime, Streamlit Cloud deployment guide, credits |
| `add-layer-view` | archived 2026-11-28 (12/12 tasks) | "Inside the model" tab (model diagram, Grad-CAM per block, agreement per block vs. gallery, outlier tokens, nearest Pokémon per layer); block selector; picture of the selected guess; "block 10 agrees best" claim corrected |
| `focus-gallery-on-am2k` | idea | AM-2k background-removed as the main condition for a tighter story |

---

## 7. Resource inventory

`output/` and `images/` are **local only** (gitignored): copy the needed files into one folder for the agent. `assets/dashboard/gallery/` is committed.

| Resource | Path | Slides |
|---|---|---|
| Gallery photos | `assets/dashboard/gallery/*.jpg` (16 animal photos) | 1, 5, 6 |
| Pokémon controls | `images/phaseII_representatives/pokemon_control/*.jpg` | 1, 5 |
| Phase I figures | `output/high-prob-pred-{animals,am2k-origina,bg-removed,_cartoonized}.png`, `output/cm-background-rm-am2k{,-cartoonized}.png` | 4 (inset), A |
| Confidence-vs-entropy scatter | export from `phase1_analysis_nonAI.ipynb` (or `src/visualisation.py` plotly) | 4 |
| Phase II combined views (25) | `output/phase2_explanations/*.png` (image, top-k, Grad-CAM, occlusion, neighbours, region matches; wide, so crop the panels) | 5, 6, A |
| Gallery manifest | `data/phaseII_representatives.csv` | 5 |
| Phase I written report | `results.ipynb` | 3–4 numbers |
| Interaction log | `docs/ai-interaction-log.md` | 7, 10, quotes |
| OpenSpec changes | `openspec/changes/archive/*/`, `openspec/specs/` | 10 |
| Dashboard | `dashboard.py`, `docs/dashboard.md`, `src/explain_layers.py`, `assets/dashboard/layer_reference.json` | 7, 9 |

**Still to produce:**
- scatter plot export;
- cropped single panels (Grad-CAM, occlusion, neighbours, region match for T1 / T3);
- "before" images of the failed designs;
- bar chart of the neighbour similarities;
- dashboard screenshot;
- all figures of the human-only pair.

---

## 8. Brief for the slide-building agent (copy and paste)

```text
You are building the first draft of a PowerPoint (.pptx) for a university final presentation
(JKU, "AI and Visualisation", team Vis-AI-Vis). Audience: instructors and students with basic ML
knowledge who do not know this project. Time limit: [[PLACEHOLDER: minutes]]. Keep it concise:
at most the 11 slides of section 5 plus a short appendix; do not add slides.

INPUTS
- FINAL_PRESENTATION.md: the official grading outline and presentation tips. Follow it strictly.
- FINAL_PRESENTATION_INSTRUCTIONS.md: all content, numbers, the slide plan (section 5) and the
  image file per slide (section 7). Use only facts from these files; do not invent numbers,
  findings or quotes.
- Image folder: [[PLACEHOLDER: path to the copied PNG/JPG files]].

RULES
1. Build the slides in the order of section 5. The slide title is the takeaway line given there
   (one concise sentence). Max ~3 short bullets per slide; visuals first, no text blocks, no
   stock photos (icons and our figures only).
2. Show findings ON the figures: add arrows, circles, highlighted numbers (e.g. "0.96 → 0.06")
   directly on the images. Crop the wide combined explanation PNGs to the relevant panel; never
   distort aspect ratios.
3. Running example: Highland cattle (triplet T1) from the first slide to the conclusion.
4. Two Phase II pairs: tag every Phase II slide in a corner with "AI pair" or "human-only pair"
   (and Phase I slides with "Phase I"), with one accent colour per pair. Give the human-only pair
   equal visual weight even though its content is missing.
5. Every [[PLACEHOLDER: ...]] becomes a clearly visible placeholder box (dashed border, grey
   "TODO: ..." text). Never fill placeholders yourself.
6. The failed-designs slide (slide 7) must state, for each failed design,
   why it failed to answer the question (required by the grading outline).
7. The AI reflection (outline section 4) must cover 4a–c explicitly; use the content of section 4.
8. Speaker notes: 3–5 plain-language sentences per slide explaining what to see in the figure.
9. Clean, light design; consistent fonts; credits on the final or appendix slide.

OUTPUT
- presentation_draft.pptx
- A list of missing images, remaining placeholders, slides that are over-full, and an estimate
  of the talk time.
```

---

## 9. Open points

- Fill in the human-only pair: sections 2, 3.3, 3.5, 4 and slides 3, 8, 10. `[[PLACEHOLDER]]`
- Look up the time limit on Moodle and trim the slide plan accordingly.
- Dashboard: done (4 tabs; all OpenSpec changes archived). Still to do:
  - deploy it on Streamlit Cloud (check the ≈ 1.9 GB memory against the limit) and add the URL;
  - take annotated screenshots: Explanation tab on T1, nearest-per-layer strip for T1 original vs. cartoonized, per-block agreement chart;
  - decide between a live demo and screenshots only (the safer choice, given the time limit).
- Produce the missing figures (section 7) and decide what goes into `suppl.md`.
