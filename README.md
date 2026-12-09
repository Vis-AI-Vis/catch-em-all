# Catch 'em All

## Project overview

We investigate out-of-distribution (OOD) misidentifications in a Pokémon classifier. The project combines real Pokémon images with real-world animal photos, look-alike cartoons and other objects, while tracking potentially spurious features such as background, outlines, colour saturation and texture.

In **Phase I**, we used confidence and entropy to identify when the model makes confident real-world misidentifications and whether background or cartoon-style transformations change those predictions. In **Phase II**, we open the black box to investigate *where* the model looks, *what* it considers similar and *how* a real animal becomes a Pokémon across transformer layers.

## Datasets and model

### Pokémon dataset

The Pokémon dataset contains approximately 2,500 images from 1,025 classes (Generations 1–9).

- [Pokémon Image Dataset](https://www.kaggle.com/datasets/hlrhegemony/pokemon-image-dataset)

The dataset can be downloaded via the following commands:

```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("hlrhegemony/pokemon-image-dataset")

print("Path to dataset files:", path)
```

### OOD datasets

We use a set of real-world animals as out-of-distribution (OOD) data:

- [Animal Image Dataset (Zooming in on Wildlife: 5400 Animal Images Across 90 Diverse Classes)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals/data)
- AM2K (20 Classes, 100 images per class, including segmentation mask that can be used to remove background): [GitHub](https://github.com/bruinxiong/animal-matting) / [Google Drive](https://drive.google.com/drive/folders/1SReB9Zma0TDfDhow7P5kiZNMwY9j9xMA)

### Model

We use a Vision Transformer (ViT-base, PyTorch/Hugging Face), pretrained on ImageNet-21k and fine-tuned on 1,025 Pokémon classes (Gen 1–9):

- [skshmjn/Pokemon-classifier-gen9-1025](https://huggingface.co/skshmjn/Pokemon-classifier-gen9-1025)

Depending on our findings, we will also compare it with the original pretrained base model (google/vit-base-patch16-224) without Pokémon fine-tuning, particularly in Phase II to investigate how fine-tuning warps the representation space and at which layer a real-world animal shifts from a biological representation to a Pokémon misidentification.

- Model checkpoints: [imzynoxprince/pokemons-image-classifier-gen1-gen9](https://huggingface.co/imzynoxprince/pokemons-image-classifier-gen1-gen9)
- Base model: [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224)

---

## Phase II – Explaining the model

In Phase II we open the black box: *where* does the model look, *what* does it consider similar, and *in which layer* does a real animal turn into a Pokémon? The results are in two places:

- **`notebooks/phase2/analysis.ipynb`** – the Phase II AI-assisted analysis notebook: representative gallery, Grad-CAM and occlusion ("where it looks"), nearest Pokémon images and "this looks like that" ("what it sees"), and the "Inside the model" view across all 12 blocks.
- **`dashboard.py`** – an interactive Streamlit dashboard: upload a photo (or pick a gallery example) and explore the model's top guesses, where it looks, where hiding hurts, the most similar Pokémon, the same photo in three versions, and what happens inside the model.
  - **Global Representation Explorer** – compares visual evidence across multiple animal and Pokémon images at different transformer blocks.
  - **Exceptional Confidence within a Species** – investigates unusually high-confidence predictions by comparing exceptional animals, typical animals from the same species, and reference Pokémon for the same target class.

### Run the dashboard

The local analysis features require no additional manually downloaded datasets or precomputation. The global analysis features require the additional animal dataset described below. To set up the dashboard with Python 3.11:

```bash
git clone git@github.com:Vis-AI-Vis/catch-em-all.git
cd catch-em-all
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard.py                # opens http://localhost:8501
```

- The first start downloads the model (≈ 330 MB, Hugging Face) and the Pokémon images (≈ 60 MB, Kaggle, no login) once; later starts are fast.
- The precomputed Pokémon representations come with the repository (`assets/dashboard/`, derived data only, no Pokémon artwork).
- The original local analysis runs on CPU; needs ≈ 2 GB RAM. Each new image takes ≈ 3 s. Global analysis may require additional processing time and storage.

Details, including deploying the dashboard on Streamlit Community Cloud: [`docs/dashboard.md`](docs/dashboard.md).

### Additional dataset for global analysis

The Global Representation Explorer and Exceptional Confidence analysis require background-removed animal images organized by species. Due to its size (approximately 2 GB), this prepared dataset is not included in the repository.

- **Download:** [INSERT DATASET DOWNLOAD URL HERE]
- **Extraction path (relative to the repository root):** `assets/animal/fg_classified/`

The extracted directory should have the following structure:

```text
assets/animal/fg_classified/
├── cat/
├── dog/
├── rabbit/
├── cattle/
└── ...
```

Make sure that the species-specific subfolders are directly inside `fg_classified/`, without an extra nested `fg_classified/` directory. After extracting the dataset, start the dashboard using the commands above. The dataset is needed for the global analysis features, not the original single-image analysis.

### Run the notebook

The notebook needs the local datasets under `images/` (see the dataset links above) and the Phase I predictions under `predictions/`:

```bash
source .venv/bin/activate                 # same environment as above
python -m src.pokemon_classifier          # Phase I predictions (cached in predictions/)
```

Then open `notebooks/phase2/analysis.ipynb` in VS Code and select this environment as the kernel (`ipykernel` is included). To use Jupyter in the browser instead, run:

```bash
pip install notebook
jupyter notebook notebooks/phase2/analysis.ipynb
```

The gallery of example images is defined in `data/phaseII_representatives.csv` and rebuilt automatically into `images/phaseII_representatives/` by the notebook.

### Further documentation

- `openspec/` – planned and implemented changes (proposals, designs, tasks) and the resulting specifications.
- `docs/ai-interaction-log.md` – detailed chronological log of the collaboration with the AI agent (Phase II was developed with AI assistance).
- [`PhaseII_AI_INTERACTION_SUMMARY.md`](PhaseII_AI_INTERACTION_SUMMARY.md) – concise summary of the AI collaboration, including useful results, failed attempts and human intervention.
- Refresh the dashboard's data bundle (only needed if the model or the gallery changes): `python -m scripts.export_dashboard_assets`.

### Credits

Pokémon images: [Pokémon Image Dataset](https://www.kaggle.com/datasets/hlrhegemony/pokemon-image-dataset) (hlrhegemony, Kaggle). Animal photos: [Animal Image Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals) (Kaggle) and AM-2k (MIT license; Li, Zhang, Maybank, Tao: *Bridging Composite and Real: Towards End-to-end Deep Image Matting*, IJCV 2021). Model: [skshmjn/Pokemon-classifier-gen9-1025](https://huggingface.co/skshmjn/Pokemon-classifier-gen9-1025). Pokémon and all related names and images are © Nintendo / Creatures Inc. / Game Freak; this is a non-commercial university project.

---

## Repository structure

The repository separates the two project phases and the two team directions:

```text
catch-em-all/
├── notebooks/
│   ├── phase1/                         # Human-only analysis and Phase I results
│   │   ├── analysis.ipynb
│   │   ├── preliminary_foreground_analysis.ipynb
│   │   └── results.ipynb
│   └── phase2/                         # AI-assisted black-box analysis
│       └── analysis.ipynb
├── src/                                # Reusable project code
│   ├── pokemon_classifier.py           # Shared model and prediction pipeline
│   ├── data.py / preprocessing.py      # Dataset loading and transformations
│   ├── gallery.py                      # Phase II representative examples
│   ├── explain_saliency.py             # Phase II: Grad-CAM and occlusion
│   ├── explain_examples.py             # Phase II: neighbours and region matches
│   ├── explain_layers.py               # Phase II: layer and transformer analysis
│   ├── global_attribution.py           # Phase II: global attribution analysis
│   ├── global_dashboard.py             # Phase II: global analysis interface
│   └── visual_evidence.py              # Phase II: visual evidence comparison
├── scripts/                            # Data exports and presentation figure generation
├── dashboard.py                        # Phase II interactive dashboard
├── docs/
│   ├── presentation/                   # Presentation outline, instructions and figures
│   ├── team/                           # Team and workload metadata
│   ├── ai-interaction-log.md           # AI-assisted Phase II interaction log
│   └── dashboard.md                    # Dashboard setup and deployment guide
├── openspec/                           # Phase II implementation plans and archived changes
├── assets/dashboard/                   # Committed, derived dashboard data
├── assets/animal/fg_classified/         # External dataset (not tracked by Git)
├── data/                               # Tracked manifest and annotations
├── PhaseII_AI_INTERACTION_SUMMARY.md   # Phase II AI-collaboration summary for the final reflection
└── requirements.txt
```

`images/`, `models/`, `predictions/`, `output/`, and `presentation_figures/` are generated or local data and are intentionally excluded from the Git repository. The external dataset at `assets/animal/fg_classified/` is also excluded.

### Phase and AI-guided separation

- **Phase I – non-AI analysis:** notebook work in `notebooks/phase1/`. It measures confidence, entropy, confident mistake pairs, background removal and cartoonization.
- **Phase II – AI-assisted analysis:** notebook and dashboard work in `notebooks/phase2/`, the `explain_*` modules in `src/`, and the global analysis modules `global_attribution.py`, `global_dashboard.py` and `visual_evidence.py`. It investigates *where* the model looks, *what* it considers similar and *how* the answer develops across layers.
- **Human-only and AI-assisted team roles:** team roles should be recorded separately below this section for each phase. The two team directions remain comparable even though they use different methods and workflows.

### Team roles by phase

- **Phase II – AI-assisted pair:** Christopher Fichtel and Tianxiang Guo. Their reflection and interaction documentation are kept in `PhaseII_AI_INTERACTION_SUMMARY.md` and `docs/ai-interaction-log.md`.
- **Phase II – human-only pair:** Thomas Hartmann and Muhid Syed Muhammad.

- **Phase I, human-only:** Tianxiang Guo, Christopher Fichtel
- **Phase I, AI-assisted:** Thomas Hartmann, Muhid Syed Muhammad


## Reproducible Phase I analysis

The repository now includes a local, read-only inference pipeline for the AM-2k
foreground images. It records the top two Pokémon predictions, top-1 confidence,
normalized entropy, top-2 margin, and top five probabilities for every image.
It also produces the all-confidence and high-confidence prediction matrices needed
for the next comparison.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Run

```bash
catch-em-all-phase1 \
  --images data/am2k/fg \
  --metadata data/am2k/metadata.csv \
  --output outputs/phase1_fg \
  --device auto \
  --batch-size 16
```

The input data, model cache, and generated outputs are intentionally excluded from
Git. The optional metadata CSV must contain `filename` and `category` columns. This
keeps category provenance visible instead of embedding an undocumented filename
rule in the analysis.

AM-2k's public `filenames_train.txt` is a shuffled split manifest, not a category
mapping. Do not infer categories from row order. If official category metadata is
unavailable, `scripts/pseudo_label_am2k.py` can create clearly marked CLIP
zero-shot suggestions for exploratory visual grouping. Those suggestions are not
ground truth and should not replace verified labels in final statistics.

```bash
python scripts/pseudo_label_am2k.py \
  --images data/am2k/fg \
  --output outputs/phase1_fg/ai_category_suggestions.csv
```

### Tests

```bash
pytest
```
