"""
Create/refresh the dashboard asset bundle in assets/dashboard/ from the local caches.

Run from the repo root (needs the local Pokémon images and the gallery):
    python -m scripts.export_dashboard_assets

Only re-run when the model or the gallery changes: every run adds a new copy of the
~50 MB bundle to the git history. To refresh only the small layer reference
(assets/dashboard/layer_reference.json), use:
    python -m scripts.export_dashboard_assets --layer-reference-only
"""

import argparse

from src.dashboard_assets import ASSETS_DIR, export_assets, export_layer_reference
from src.gallery import load_manifest
from src.pokemon_classifier import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer-reference-only", action="store_true", help="only write layer_reference.json")
    args = parser.parse_args()
    model, image_processor = load_model()
    model.requires_grad_(False)
    if not args.layer_reference_only:
        export_assets(model, image_processor, load_manifest())
    print(f"wrote {export_layer_reference(model, image_processor)}")
    out = ASSETS_DIR
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print(f"{path.relative_to(ASSETS_DIR.parent.parent)}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
