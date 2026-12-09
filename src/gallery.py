"""
Representative gallery for Phase II: a small, curated set of example images on which
all explanation methods are run and compared.

Workflow (see phase2_analysis_AI.ipynb, section "Representative gallery"):
1. load_predictions()            the saved Phase I predictions (no model needed)
2. *_candidates()                ranked candidates per category
3. entry() / triplet_entries()   turn the chosen candidates into manifest rows
4. save_manifest()               data/phaseII_representatives.csv (tracked by git)
5. build_gallery()               copy the images to images/phaseII_representatives/
6. GalleryDataset                load the gallery with its metadata
"""

import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_DIR = REPO_ROOT / "predictions"
MANIFEST_PATH = REPO_ROOT / "data" / "phaseII_representatives.csv"
GALLERY_DIR = REPO_ROOT / "images" / "phaseII_representatives"

CONFIDENCE_THRESHOLD = 0.5  # Phase I used 0.7

POKEMON_DATASET = "pokemon"
ANIMAL_DATASETS = (
    "animals",
    "am2k_original",
    "am2k_bg_removed",
    "am2k_bg_removed_cartoonized",
)
# The same 2000 AM-2k photos in three styles, matched by <class>/<file stem>
TRIPLET_DATASETS = {
    "original": "am2k_original",
    "bg_removed": "am2k_bg_removed",
    "cartoonized": "am2k_bg_removed_cartoonized",
}

CATEGORIES = (
    "confident_mistake",
    "style_triplet",
    "properly_uncertain",
    "pokemon_control",
)
MANIFEST_COLUMNS = [
    "image_id",
    "category",
    "group_id",
    "source_dataset",
    "source_path",
    "gallery_path",
    "true_label",
    "predicted_label",
    "confidence",
    "entropy_norm",
    "reason",
]
_TEXT_COLUMNS = [c for c in MANIFEST_COLUMNS if c not in ("confidence", "entropy_norm")]


# --- 1. Phase I predictions -------------------------------------------------------


def to_repo_relative(path):
    """Repo-relative POSIX path, so paths work on every teammate's machine."""
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(REPO_ROOT)
    return path.as_posix()


def load_predictions(datasets=(POKEMON_DATASET, *ANIMAL_DATASETS)):
    """
    Saved Phase I predictions per dataset, with repo-relative image paths.

    Returns a dict: dataset name -> DataFrame with the columns of the prediction CSVs
    plus "dataset" and "key" (<class>/<file stem>, used to match the AM-2k versions).
    """
    predictions = {}
    for name in datasets:
        df = pd.read_csv(PREDICTIONS_DIR / f"{name}_predictions.csv")
        df["image_path"] = df["image_path"].map(to_repo_relative)
        df["dataset"] = name
        df["key"] = df["image_path"].map(
            lambda p: f"{Path(p).parent.name}/{Path(p).stem}"
        )
        predictions[name] = df
    return predictions


def missing_files(predictions):
    """Image paths of the predictions that do not exist locally (should be empty)."""
    return [
        path
        for df in predictions.values()
        for path in df["image_path"]
        if not (REPO_ROOT / path).exists()
    ]


# --- 2. Candidates per category ---------------------------------------------------


def confident_mistake_candidates(
    predictions, threshold=CONFIDENCE_THRESHOLD, datasets=ANIMAL_DATASETS, per_pair=5
):
    """
    Animal images predicted as a Pokémon with confidence > threshold.

    Every animal prediction is a mistake (animals are no Pokémon classes). Rows are
    sorted by how often their (animal, Pokémon) pair occurs in the dataset, then by
    confidence; "pair_count" holds that frequency. per_pair=None returns all images.
    """
    frames = []
    for name in datasets:
        df = predictions[name]
        df = df[df["confidence"] > threshold].copy()
        df["pair_count"] = df.groupby(["true_label", "predicted_label"])[
            "image_path"
        ].transform("size")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).sort_values(
        ["pair_count", "true_label", "predicted_label", "confidence"],
        ascending=[False, True, True, False],
    )
    if per_pair is not None:
        df = df.groupby(["dataset", "true_label", "predicted_label"], sort=False).head(
            per_pair
        )
    return df.reset_index(drop=True)


def properly_uncertain_candidates(predictions, datasets=ANIMAL_DATASETS, n=10):
    """Animal images with the highest normalized entropy (the model is properly unsure)."""
    df = pd.concat([predictions[name] for name in datasets], ignore_index=True)
    return df.nlargest(n, "entropy_norm").reset_index(drop=True)


def style_triplet_candidates(predictions, threshold=CONFIDENCE_THRESHOLD):
    """
    The original, background-removed and cartoonized version of each AM-2k photo,
    one row per photo with the columns <column>_<version> (e.g. confidence_cartoonized).

    "flip" marks photos that are confident (> threshold) with the background removed but
    not after cartoonizing; they are ranked first, by their drop in confidence.
    """
    wide = None
    for version, name in TRIPLET_DATASETS.items():
        df = predictions[name][
            [
                "key",
                "true_label",
                "image_path",
                "predicted_label",
                "confidence",
                "entropy_norm",
            ]
        ]
        df = df.rename(
            columns={c: f"{c}_{version}" for c in df.columns if c not in ("key", "true_label")}
        )
        wide = df if wide is None else wide.merge(df, on=["key", "true_label"])

    wide["flip"] = (wide["confidence_bg_removed"] > threshold) & (
        wide["confidence_cartoonized"] <= threshold
    )
    wide["confidence_drop"] = (
        wide["confidence_bg_removed"] - wide["confidence_cartoonized"]
    )
    return wide.sort_values(
        ["flip", "confidence_drop"], ascending=[False, False]
    ).reset_index(drop=True)


def pokemon_control_candidates(predictions, classes):
    """
    Correctly classified Pokémon images of the given classes (e.g. the Pokémon that
    animals are mistaken for). Returns (candidates, classes without any correct image).
    """
    df = predictions[POKEMON_DATASET]
    df = df[
        (df["true_label"] == df["predicted_label"]) & df["true_label"].isin(classes)
    ]
    df = df.sort_values(["true_label", "confidence"], ascending=[True, False])
    missing = sorted(set(classes) - set(df["true_label"]))
    return df.reset_index(drop=True), missing


# --- 3. Manifest -------------------------------------------------------------------


def _gallery_path(category, group_id, dataset, image_path):
    """images/phaseII_representatives/<category>/[<group>__]<dataset>__<class>__<file>"""
    path = Path(image_path)
    prefix = f"{group_id}__" if group_id else ""
    name = f"{prefix}{dataset}__{path.parent.name}__{path.name}"
    return to_repo_relative(GALLERY_DIR / category / name)


def entry(predictions, dataset, image_path, category, reason, group_id=""):
    """One manifest row for an image of a dataset (image_path: repo-relative)."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category {category!r}, expected one of {CATEGORIES}")
    rows = predictions[dataset]
    row = rows[rows["image_path"] == to_repo_relative(image_path)]
    if len(row) != 1:
        raise ValueError(f"{image_path} not found in the predictions of {dataset}")
    row = row.iloc[0]
    gallery_path = _gallery_path(category, group_id, dataset, row["image_path"])
    return {
        "image_id": Path(gallery_path).stem,
        "category": category,
        "group_id": group_id,
        "source_dataset": dataset,
        "source_path": row["image_path"],
        "gallery_path": gallery_path,
        "true_label": row["true_label"],
        "predicted_label": row["predicted_label"],
        "confidence": float(row["confidence"]),
        "entropy_norm": float(row["entropy_norm"]),
        "reason": reason,
    }


def triplet_entries(predictions, key, reason, group_id):
    """Three manifest rows (original, background removed, cartoonized) of an AM-2k photo."""
    entries = []
    for name in TRIPLET_DATASETS.values():
        df = predictions[name]
        path = df.loc[df["key"] == key, "image_path"]
        if len(path) != 1:
            raise ValueError(f"{key} not found in {name}")
        entries.append(
            entry(predictions, name, path.iloc[0], "style_triplet", reason, group_id)
        )
    return entries


def make_manifest(entries):
    """DataFrame of manifest rows, in the given order; image ids must be unique."""
    manifest = pd.DataFrame(entries, columns=MANIFEST_COLUMNS)
    duplicates = manifest["image_id"][manifest["image_id"].duplicated()]
    if len(duplicates):
        raise ValueError(f"Images selected twice: {list(duplicates)}")
    return manifest


def save_manifest(manifest, path=MANIFEST_PATH):
    absolute = manifest["source_path"].map(lambda p: Path(p).is_absolute())
    if absolute.any():
        raise ValueError("The manifest must only contain repo-relative paths")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest[MANIFEST_COLUMNS].to_csv(path, index=False)
    return path


def load_manifest(path=MANIFEST_PATH):
    return pd.read_csv(
        path, dtype={c: str for c in _TEXT_COLUMNS}, keep_default_na=False
    )[MANIFEST_COLUMNS]


# --- 4. Gallery folder -------------------------------------------------------------


def build_gallery(manifest, prune=True):
    """
    Copy every manifest image to its gallery_path. Existing identical files are skipped,
    so building twice changes nothing. Missing source images are reported, the rest is
    still copied. prune=True removes gallery files that are no longer in the manifest.

    Returns a dict with the lists "copied", "skipped", "missing" and "removed".
    """
    report = {"copied": [], "skipped": [], "missing": [], "removed": []}
    for row in manifest.itertuples():
        src, dst = REPO_ROOT / row.source_path, REPO_ROOT / row.gallery_path
        if not src.exists():
            report["missing"].append(row.source_path)
            continue
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            report["skipped"].append(row.gallery_path)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        report["copied"].append(row.gallery_path)

    if prune and GALLERY_DIR.exists():
        wanted = {REPO_ROOT / p for p in manifest["gallery_path"]}
        for path in GALLERY_DIR.rglob("*"):
            if path.is_file() and path not in wanted:
                path.unlink()
                report["removed"].append(to_repo_relative(path))

    print(
        ", ".join(f"{len(v)} {k}" for k, v in report.items())
        + f" ({len(manifest)} images in the manifest)"
    )
    for path in report["missing"]:
        print(f"  missing source image: {path}")
    return report


# --- 5. Loading --------------------------------------------------------------------


class GalleryDataset(Dataset):
    """
    The gallery images in manifest order, each with its manifest row as metadata.

    __getitem__ returns (pixel_values, idx) like the other datasets return an index;
    meta(idx) gives the manifest row, path(idx) the image file.
    categories: optional subset of CATEGORIES; members of a triplet stay together.
    """

    def __init__(self, processor, manifest=None, categories=None):
        manifest = load_manifest() if manifest is None else manifest
        if categories is not None:
            manifest = manifest[manifest["category"].isin(categories)]
        # Keep the manifest order, but move triplet members next to the first one
        group = manifest["group_id"].where(manifest["group_id"] != "", manifest["image_id"])
        first = {g: i for i, g in reversed(list(enumerate(group)))}
        order = sorted(range(len(manifest)), key=lambda i: (first[group.iloc[i]], i))
        self.manifest = manifest.iloc[order].reset_index(drop=True)
        self.processor = processor
        self.name = "phaseII_representatives"

        missing = [p for p in self.manifest["gallery_path"] if not (REPO_ROOT / p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} gallery images missing, run build_gallery(load_manifest()) first"
            )

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        img = Image.open(self.path(idx)).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), idx

    def path(self, idx):
        return REPO_ROOT / self.manifest.loc[idx, "gallery_path"]

    def meta(self, idx):
        return self.manifest.loc[idx].to_dict()
