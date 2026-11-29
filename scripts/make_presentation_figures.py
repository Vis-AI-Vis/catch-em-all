"""
Create the figures for the final presentation in presentation_figures/ (gitignored: the
figures contain Pokémon artwork).

Run from the repo root (needs the local images, predictions and caches):
    python -m scripts.make_presentation_figures
"""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

from src.explain_examples import MATCH_LAYER, neighbours, region_matches
from src.explain_layers import analyse_layers
from src.explain_saliency import agreement, grad_cam, load_image, occlusion
from src.dashboard_assets import load_layer_reference
from src.pokemon_classifier import REPO_ROOT, load_model
from src.visualisation import (
    HIGHLIGHT, INK, SERIES_COLOURS, show_block_agreement, show_neighbours, show_saliency,
)

OUT = REPO_ROOT / "presentation_figures"
GALLERY = REPO_ROOT / "images" / "phaseII_representatives"
T1 = {v: GALLERY / "style_triplet" / f"T1__{d}__cattle__m_33868b43.jpg" for v, d in
      [("original", "am2k_original"), ("background removed", "am2k_bg_removed"), ("cartoonized", "am2k_bg_removed_cartoonized")]}
T3 = {v: GALLERY / "style_triplet" / f"T3__{d}__antelope__m_6ec83dc3.jpg" for v, d in
      [("original", "am2k_original"), ("background removed", "am2k_bg_removed"), ("cartoonized", "am2k_bg_removed_cartoonized")]}
BISON = GALLERY / "confident_mistake" / "animals__bison__79e1610d01.jpg"
DPI = 200


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def letterbox(ax, width, height, aspect):
    if width / height < aspect:
        pad = (height * aspect - width) / 2
        ax.set_xlim(-0.5 - pad, width - 0.5 + pad)
        ax.set_ylim(height - 0.5, -0.5)
    else:
        pad = (width / aspect - height) / 2
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5 + pad, -0.5 - pad)


def box_patch(box, colour=HIGHLIGHT, lw=3):
    x0, y0, x1, y1 = box
    return Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=lw, ec=colour)


def composed_t1(model, proc):
    """Highland cattle (background removed): Grad-CAM + occlusion (block 10), nearest Pokémon,
    horn <-> horn region match with arrows."""
    path = T1["background removed"]
    img = load_image(path)
    cam = grad_cam(model, proc, path)
    occ = occlusion(model, proc, path)
    nbrs = neighbours(model, proc, path, k=3)
    matches = region_matches(model, proc, path, cam=cam)
    # first match that is a Bouffalant image (the horn <-> horn example)
    m = matches["matches"]
    match = m[m["label"] == "Bouffalant"].iloc[0] if (m["label"] == "Bouffalant").any() else m.iloc[0]

    fig = plt.figure(figsize=(16, 9.5))
    grid = fig.add_gridspec(2, 6, height_ratios=[1.1, 1], hspace=0.35, wspace=0.25)
    ax_in = fig.add_subplot(grid[0, 0:2])
    ax_in.imshow(img); ax_in.axis("off")
    ax_in.set_title(f"Highland cattle (background removed)\nmodel: {cam['label']} ({cam['probability']:.0%})", color=INK, fontsize=12)
    show_saliency(img, cam, "grad_cam", ax=fig.add_subplot(grid[0, 2:4]), bar_label=False,
                  title=f"Where it looks (Grad-CAM, block 10)")
    show_saliency(img, occ, "occlusion", ax=fig.add_subplot(grid[0, 4:6]), bar_label=False,
                  title=f"Where hiding hurts (occlusion) · agreement {agreement(cam, occ):.2f}")

    nb_axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for ax, r in zip(nb_axes, nbrs.itertuples()):
        ax.imshow(load_image(REPO_ROOT / r.image_path)); ax.axis("off")
        ax.set_title(f"{r.rank}. {r.label} ({r.similarity:.2f})", fontsize=11, color=INK)
    nb_axes[1].text(0.5, 1.28, "Most similar Pokémon images (layer 12)", transform=nb_axes[1].transAxes,
                    ha="center", fontsize=12, color=INK)

    ax_q, ax_m = fig.add_subplot(grid[1, 3:5]), fig.add_subplot(grid[1, 5])
    ax_q.imshow(img); ax_q.axis("off"); ax_q.add_patch(box_patch(matches["region_box"]))
    match_img = load_image(REPO_ROOT / match["image_path"])
    ax_m.imshow(match_img); ax_m.axis("off"); ax_m.add_patch(box_patch(match["box"]))
    ax_q.set_title("This region (horn) …", fontsize=12, color=INK)
    ax_m.set_title(f"… looks like this\n{match['label']} ({match['similarity']:.2f})", fontsize=11, color=INK)
    qx = (matches["region_box"][0] + matches["region_box"][2]) / 2
    qy = (matches["region_box"][1] + matches["region_box"][3]) / 2
    mx, my = (match["box"][0] + match["box"][2]) / 2, (match["box"][1] + match["box"][3]) / 2
    for ax, (x, y), (w, h) in [(ax_q, (qx, qy), img.size), (ax_m, (mx, my), match_img.size)]:
        ax.annotate("horn", xy=(x, y), xytext=(x + 0.18 * w if x < 0.6 * w else x - 0.3 * w, y + 0.25 * h),
                    color=HIGHLIGHT, fontsize=12, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT, lw=2.5))
    fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=ax_q.transData, xyB=(mx, my), coordsB=ax_m.transData,
                                   arrowstyle="-|>", color=HIGHLIGHT, lw=2, ls="--", mutation_scale=20))
    save(fig, "04_T1_cattle_explanation_composed.png")
    return match


def triplets(model, proc):
    """T1 cattle and T3 antelope in three versions with the confidence for the Phase I mistake."""
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15], hspace=0.35, wspace=0.15)
    for row, (name, triplet, target) in enumerate([("Highland cattle", T1, "Bouffalant"), ("Antelope", T3, "Sawsbuck")]):
        imgs = {v: load_image(p) for v, p in triplet.items()}
        aspect = max(i.width / i.height for i in imgs.values())
        probs = {}
        for col, (version, img) in enumerate(imgs.items()):
            probs[version] = grad_cam(model, proc, triplet[version], target=target)["probability"]
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            letterbox(ax, img.width, img.height, aspect)
            ax.set_title(f"{version}\nP({target}) = {probs[version]:.0%}", fontsize=12, color=INK)
        ax = fig.add_subplot(grid[row, 3])
        colours = [SERIES_COLOURS[0], SERIES_COLOURS[0], SERIES_COLOURS[1]]
        ax.bar(range(3), [probs[v] for v in imgs], color=colours)
        for x, v in enumerate(imgs):
            ax.text(x, probs[v] + 0.03, f"{probs[v]:.0%}", ha="center", fontsize=11, color=INK)
        ax.set_xticks(range(3)); ax.set_xticklabels(["original", "bg removed", "cartoon"], fontsize=10)
        ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0%", "50%", "100%"])
        ax.set_title(f"{name} → {target}", fontsize=12, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(0.5, 0.005, "Background removed and cartoonized versions are also cropped to the animal (frames padded to the same shape).",
             ha="center", fontsize=10, color="#777")
    save(fig, "05_triplets_T1_cattle_T3_antelope_confidence.png")


def failed_designs(model, proc, t1_match):
    """Before/after pairs of methods that did not work at first."""
    # a) Grad-CAM: classic on the last block vs. token-wise on block 10
    img = load_image(BISON)
    before = grad_cam(model, proc, BISON, layer=-1, weighting="channel_mean")
    after = grad_cam(model, proc, BISON)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    show_saliency(img, before, "grad_cam", ax=axes[0], bar_label=False, title="Before: classic Grad-CAM, last block\n(marks a background corner)")
    show_saliency(img, after, "grad_cam", ax=axes[1], bar_label=False, title="After: token-wise Grad-CAM, block 10\n(marks the head/horn region)")
    save(fig, "06a_failed_gradcam_last_block_vs_block10.png")

    # b) Occlusion: probability, 32 px vs. log-probability, 64 px
    before = occlusion(model, proc, BISON, size=32, stride=16, score="probability")
    after = occlusion(model, proc, BISON)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    show_saliency(img, before, "occlusion", ax=axes[0], bar_label=False,
                  title=f"Before: probability drop, 32 px squares\n(max. drop {before['grid'].max():.3f} at 99% confidence)")
    show_saliency(img, after, "occlusion", ax=axes[1], bar_label=False,
                  title=f"After: log-probability drop, 64 px squares\n(max. drop {after['grid'].max():.3f} – still small)")
    fig.text(0.5, -0.02, "At 99% confidence, hiding any single square barely changes the answer: the evidence is spread "
             "over the whole animal.", ha="center", fontsize=10, color="#555")
    save(fig, "06b_failed_occlusion_saturation.png")

    # c) Occlusion fill: white vs. grey (mean)
    path = T1["background removed"]; img = load_image(path)
    white = occlusion(model, proc, path, target="Bouffalant", fill="white")
    grey = occlusion(model, proc, path, target="Bouffalant", fill="mean")
    vmax = max(white["map"].max(), grey["map"].max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    show_saliency(img, white, "occlusion", ax=axes[0], vmax=vmax, bar_label=False,
                  title=f"Before: white squares (= Pokémon background)\nmax. drop {white['grid'].max():.2f}")
    show_saliency(img, grey, "occlusion", ax=axes[1], vmax=vmax, bar_label=False,
                  title=f"After: grey (image mean) squares\nmax. drop {grey['grid'].max():.2f}")
    save(fig, "06c_failed_occlusion_white_fill.png")

    # d) "This looks like that": final layer vs. block 10
    cam = grad_cam(model, proc, path)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    for row, (layer, label) in enumerate([(12, "Before: layer 12\n(partly horns, partly mouth/body)"),
                                          (MATCH_LAYER, "After: block 10\n(horn ↔ horns / tusk)")]):
        res = region_matches(model, proc, path, k=3, cam=cam, layer=layer)
        axes[row, 0].imshow(img); axes[row, 0].add_patch(box_patch(res["region_box"]))
        axes[row, 0].set_title("query region", fontsize=10, color=INK)
        for ax, r in zip(axes[row, 1:], res["matches"].itertuples()):
            ax.imshow(load_image(REPO_ROOT / r.image_path)); ax.add_patch(box_patch(r.box))
            ax.set_title(f"{r.label} ({r.similarity:.2f})", fontsize=10, color=INK)
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].text(-0.05, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, va="center",
                          ha="right", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "06d_failed_region_match_layer12_vs_block10.png")

    # e) Block 10 is not uniquely best: per-block agreement (bison vs. gallery)
    occ = occlusion(model, proc, BISON)
    layers = analyse_layers(model, proc, BISON, occ)
    fig = show_block_agreement(layers["agreement"], load_layer_reference(), highlight_block=10)
    fig.axes[0].set_title("Agreement with occlusion per block (bison vs. 25 gallery images)", fontsize=10, color=INK)
    save(fig, "06e_block_agreement_not_uniquely_block10.png")


def local_demo_card():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    ax.text(0.02, 0.85, "Live demo – explanation dashboard", fontsize=20, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(0.02, 0.55, "pip install -r requirements.txt\nstreamlit run dashboard.py   →   http://localhost:8501",
            fontsize=14, family="monospace", color=INK, transform=ax.transAxes, va="top")
    ax.text(0.02, 0.08, "Not deployed online yet (Streamlit Community Cloud prepared, see docs/dashboard.md)",
            fontsize=11, color="#777", transform=ax.transAxes)
    save(fig, "08_dashboard_local_demo.png")


def main():
    OUT.mkdir(exist_ok=True)
    model, proc = load_model()
    model.requires_grad_(False)

    shutil.copy2(T1["original"], OUT / "01_highland_cattle.jpg")
    shutil.copy2(REPO_ROOT / "images" / "pokemon" / "Bouffalant" / "0.jpg", OUT / "02_bouffalant_pokemon.jpg")
    shutil.copy2(REPO_ROOT / "predictions" / "confidence_vs_entropy.png", OUT / "03_phase1_confidence_vs_entropy.png")
    print("copied 01-03")

    match = composed_t1(model, proc)
    triplets(model, proc)
    failed_designs(model, proc, match)
    local_demo_card()

    appendix = OUT / "appendix"
    appendix.mkdir(exist_ok=True)
    for name in ["animals__bison__79e1610d01", "animals__pigeon__6fd90b8b1e", "animals__deer__8b998cb9ec",
                 "am2k_original__zebra__m_65bc9052", "T2__am2k_original__cat__m_e2b08b86",
                 "T3__am2k_bg_removed__antelope__m_6ec83dc3", "animals__koala__9f8451e1c5", "pokemon__Bouffalant__0"]:
        shutil.copy2(REPO_ROOT / "output" / "phase2_explanations" / f"{name}.png", appendix / f"{name}.png")
    print("copied appendix examples")


if __name__ == "__main__":
    main()
