"""
Create/refresh the dashboard asset bundle in assets/dashboard/ from the local caches.

Run from the repo root (needs the local Pokémon images and the gallery):
    python -m scripts.export_dashboard_assets

Only re-run when the model or the gallery changes: every run adds a new copy of the
~50 MB bundle to the git history.
"""

from src.dashboard_assets import ASSETS_DIR, export_assets
from src.gallery import load_manifest
from src.pokemon_classifier import load_model


def main():
    model, image_processor = load_model()
    out = export_assets(model, image_processor, load_manifest())
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print(f"{path.relative_to(ASSETS_DIR.parent.parent)}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
