# CATCH EM ALL

Task:
We investigate Out-of-Distribution (OOD) misidentifications in a Pokémon classifier using a mixed dataset of real Pokémon, maybe look-alike cartoons, and real-world animals (axolotls, caterpillars, pigeons, etc.) and maybe objects (keychains), systematically tagged with spurious features (background type, outlines, color saturation, and texture).
Our goal is to visually analyze model confidence and entropy in Phase I to identify which visual triggers cause high-confidence real-world misidentifications versus when they are successfully avoided. Building on these findings, we will open the black box in Phase II using different methods to trace how real-world misidentifications are created or avoided across layers, pinpointing the exact features and layers that pull a real photo into a Pokémon cluster or keep the model properly uncertain.

*Pokemon Dataset:* https://www.kaggle.com/datasets/hlrhegemony/pokemon-image-dataset

The Dataset ca be downloaded via the following commands:
import kagglehub

# Download latest version
path = kagglehub.dataset_download("hlrhegemony/pokemon-image-dataset")

print("Path to dataset files:", path)

OOD Datasets - a set of real world animals:
*Animal Image Dataset (Zooming in on Wildlife: 5400 Animal Images Across 90 Diverse Classes)*: https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals/data 

*AM2K (20 Classes, 100 images per class, including segmentation mask that can be used to remove background):*
https://github.com/bruinxiong/animal-matting respectively https://drive.google.com/drive/folders/1SReB9Zma0TDfDhow7P5kiZNMwY9j9xMA 

Model:
 We use a Vision Transformer (ViT-base, PyTorch/Hugging Face), pretrained on ImageNet-21k and fine-tuned on 1,025 Pokémon classes (Gen 1–9):
 https://huggingface.co/skshmjn/Pokemon-classifier-gen9-1025 

Depending on our findings, we will also compare it with the original pretrained base model (google/vit-base-patch16-224) without Pokémon fine-tuning, particularly in Phase II to investigate how fine-tuning warps the representation space and at which layer a real-world animal shifts from a biological representation to a Pokémon misidentification.
•    Model checkpoints: https://huggingface.co/imzynoxprince/pokemons-image-classifier-gen1-gen9
•    Base model: https://huggingface.co/google/vit-base-patch16-224
---

## Phase II – Explaining the model

In Phase II we open the black box: *where* does the model look, *what* does it consider similar, and *in which layer* does a real animal turn into a Pokémon? The results are in two places:

- **`phase2_analysis_AI.ipynb`** – the analysis notebook: representative gallery, Grad-CAM and occlusion ("where it looks"), nearest Pokémon images and "this looks like that" ("what it sees"), the "Inside the model" view across all 12 blocks, and the findings.
- **`dashboard.py`** – an interactive Streamlit dashboard: upload a photo (or pick a gallery example) and explore the model's top guesses, where it looks, where hiding hurts, the most similar Pokémon, the same photo in three versions, and what happens inside the model.

### Run the dashboard

No datasets and no precomputation needed – only Python 3.11:

```bash
git clone git@github.com:Vis-AI-Vis/catch-em-all.git
cd catch-em-all
git checkout chris/phase2-analysis        # until merged into main
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard.py                # opens http://localhost:8501
```

- The first start downloads the model (≈ 330 MB, Hugging Face) and the Pokémon images (≈ 60 MB, Kaggle, no login) once; later starts are fast.
- The precomputed Pokémon representations come with the repository (`assets/dashboard/`, derived data only, no Pokémon artwork).
- Runs on CPU; needs ≈ 2 GB RAM. Each new image takes ≈ 3 s.

Details, including deploying the dashboard on Streamlit Community Cloud: [`docs/dashboard.md`](docs/dashboard.md).

### Run the notebook

The notebook needs the local datasets under `images/` (see the dataset links above) and the Phase I predictions under `predictions/`:

```bash
source .venv/bin/activate                 # same environment as above
python -m src.pokemon_classifier          # Phase I predictions (cached in predictions/)
```

Then open `phase2_analysis_AI.ipynb` in VS Code and select this environment as kernel (`ipykernel` is included). To use the browser-based Jupyter instead, run `pip install notebook` once and then `jupyter notebook phase2_analysis_AI.ipynb`.

The gallery of example images is defined in `data/phaseII_representatives.csv` and rebuilt automatically into `images/phaseII_representatives/` by the notebook.

### Further documentation

- `openspec/` – planned and implemented changes (proposals, designs, tasks) and the resulting specifications.
- `docs/ai-interaction-log.md` – log of the collaboration with the AI agent (Phase II was developed with AI assistance).
- Refresh the dashboard's data bundle (only needed if the model or the gallery changes): `python -m scripts.export_dashboard_assets`.

### Credits

Pokémon images: [Pokémon Image Dataset](https://www.kaggle.com/datasets/hlrhegemony/pokemon-image-dataset) (hlrhegemony, Kaggle). Animal photos: [Animal Image Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals) (Kaggle) and AM-2k (MIT license; Li, Zhang, Maybank, Tao: *Bridging Composite and Real: Towards End-to-end Deep Image Matting*, IJCV 2021). Model: [skshmjn/Pokemon-classifier-gen9-1025](https://huggingface.co/skshmjn/Pokemon-classifier-gen9-1025). Pokémon and all related names and images are © Nintendo / Creatures Inc. / Game Freak; this is a non-commercial university project.
