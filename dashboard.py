"""
Catch 'em all - why does a Pokémon classifier think a real animal is a Pokémon?

Interactive dashboard for the Phase II explanations. Start from the repo root:
    streamlit run dashboard.py

Runs on a fresh machine (e.g. Streamlit Community Cloud): the Pokémon representations come
from assets/dashboard/, the Pokémon images are downloaded from Kaggle and the model from
Hugging Face on first start. See docs/dashboard.md.
"""

import hashlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# Note: do not import src.pokemon_classifier here - it lists the local dataset folders on
# import, which do not exist on a fresh machine.
from src.dashboard_assets import load_bank, load_gallery, load_layer_reference, load_meta, missing_images, pokemon_image_root
from src.explain_examples import FINAL_LAYER, neighbours, region_matches
from src.explain_layers import analyse_layers
from src.global_dashboard import render_global_attribution
from src.explain_saliency import agreement, grad_cam, occlusion, preprocess, top_k
from src.visualisation import (
    INK, SERIES_COLOURS, show_block_agreement, show_block_maps, show_model_diagram, show_nearest_per_layer,
    show_neighbours, show_outlier_profile, show_region_matches, show_saliency,
)

REPO_ROOT = Path(__file__).resolve().parent
MODEL_ID = "skshmjn/Pokemon-classifier-gen9-1025"
MAX_SIDE = 1024  # uploads are downscaled to this longest side
BATCH_SIZE = 8  # small batches keep the peak memory low (Streamlit Community Cloud)
DEFAULT_BLOCK = 10  # Grad-CAM block shown by default (see the "Inside the model" tab for why)
CATEGORY_NAMES = {
    "confident_mistake": "Confident mistake",
    "style_triplet": "Same photo, 3 versions",
    "properly_uncertain": "Model is unsure",
    "pokemon_control": "Real Pokémon",
}

st.set_page_config(page_title="Catch 'em all – why a Pokémon?", page_icon="🔍", layout="wide")


# --- Resources: loaded once per server process ----------------------------------------


@st.cache_resource(show_spinner="Loading the Pokémon classifier (first start downloads ≈ 330 MB) …")
def get_model():
    from transformers import ViTForImageClassification, ViTImageProcessor

    local_cache = REPO_ROOT / "models"
    cache_dir = local_cache if local_cache.is_dir() else None
    model = ViTForImageClassification.from_pretrained(MODEL_ID, cache_dir=cache_dir).eval()
    model.requires_grad_(False)  # Grad-CAM only needs input/activation gradients: saves ≈ 0.9 GB
    processor = ViTImageProcessor.from_pretrained(MODEL_ID, cache_dir=cache_dir)
    return model, processor


@st.cache_resource(show_spinner="Loading the Pokémon images and their representations (first start downloads ≈ 60 MB) …")
def get_pokemon():
    root = pokemon_image_root()
    bank = load_bank(root)
    return bank, load_gallery(root), missing_images(bank)


# --- Per-image computations, cached by image content -----------------------------------


def image_key(data):
    return hashlib.sha1(data).hexdigest()


def open_image(data):
    """PIL image from bytes, RGB, longest side at most MAX_SIDE. Raises ValueError if unreadable."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("This file is not a readable image.") from error
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


@st.cache_data(show_spinner=False, max_entries=64)
def compute_top(data, key):
    model, processor = get_model()
    return top_k(model, preprocess(open_image(data), processor)[1], 5)


@st.cache_data(show_spinner=False, max_entries=64)
def compute_occlusion(data, key, target):
    model, processor = get_model()
    return occlusion(model, processor, open_image(data), target=target, batch_size=BATCH_SIZE)


@st.cache_data(show_spinner=False, max_entries=256)
def compute_cam(data, key, target, block=DEFAULT_BLOCK):
    """Grad-CAM of one block (1..12) for one target; cached per block, occlusion is not recomputed."""
    model, processor = get_model()
    return grad_cam(model, processor, open_image(data), target=target, layer=block - 1)


@st.cache_data(show_spinner=False, max_entries=32)
def compute_layers(data, key, target):
    """Everything for the 'Inside the model' tab (reuses the cached occlusion map)."""
    model, processor = get_model()
    bank = get_pokemon()[0]
    occ = compute_occlusion(data, key, target)
    return analyse_layers(model, processor, open_image(data), occ, target=target, bank=bank)


@st.cache_data(show_spinner=False, max_entries=128)
def compute_neighbours(data, key, layer, k=5):
    model, processor = get_model()
    bank = get_pokemon()[0]
    return neighbours(model, processor, open_image(data), k=k, layer=layer, bank=bank)


@st.cache_data(show_spinner=False, max_entries=64)
def compute_regions(data, key, target):
    model, processor = get_model()
    bank = get_pokemon()[0]
    cam = compute_cam(data, key, target, DEFAULT_BLOCK)  # region matches are defined at block 10
    return region_matches(model, processor, open_image(data), cam=cam, bank=bank, batch_size=BATCH_SIZE)


# --- Small drawing helpers -------------------------------------------------------------


def letterbox(ax, width, height, aspect):
    """Pad the view of an image of size width x height to the given width/height aspect, so images
    of different shapes (e.g. a full photo and a crop of it) are shown in equally shaped frames."""
    if width / height < aspect:
        pad = (height * aspect - width) / 2
        ax.set_xlim(-0.5 - pad, width - 0.5 + pad)
        ax.set_ylim(height - 0.5, -0.5)
    else:
        pad = (width / aspect - height) / 2
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5 + pad, -0.5 - pad)


def show_figure(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def top_guesses_figure(guesses, selected):
    labels = [label for label, _ in guesses][::-1]
    probs = [p for _, p in guesses][::-1]
    colours = [SERIES_COLOURS[1] if label == selected else SERIES_COLOURS[0] for label in labels]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.barh(labels, probs, color=colours)
    for y, p in enumerate(probs):
        ax.text(min(p + 0.02, 0.85), y, f"{p:.0%}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.tick_params(labelsize=9, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def pokemon_image(label):
    """Path of one dataset image of a Pokémon (any), or None if the dataset has none."""
    index = get_pokemon()[0].index
    paths = index.loc[index["label"] == label, "image_path"]
    return str(REPO_ROOT / paths.iloc[0]) if len(paths) else None


def likeness_text(similarity):
    """Plain-language reading of the similarity to the nearest Pokémon image (layer 12)."""
    if similarity >= 0.85:
        return "as close as real Pokémon images are to each other"
    if similarity >= 0.6:
        return "close – in the range of the animals the model confidently mistakes for a Pokémon"
    return "far away – like animals the model is properly unsure about"


# --- Sidebar: input and settings -------------------------------------------------------

model, processor = get_model()
bank, gallery, missing = get_pokemon()

st.sidebar.title("🔍 Catch 'em all")
st.sidebar.markdown(
    "Why does a Pokémon classifier think a real animal is a Pokémon? "
    "**Find out by selecting an image from the gallery or uploading your own.**"
)

versions = {"am2k_original": "original", "am2k_bg_removed": "background removed",
            "am2k_bg_removed_cartoonized": "cartoonized"}


def example_label(i):
    row = gallery.loc[i]
    label = f"{CATEGORY_NAMES.get(row['category'], row['category'])}: {row['true_label']}"
    if row["group_id"]:
        label += f" ({versions.get(row['source_dataset'], row['source_dataset'])})"
    return label


st.sidebar.subheader("Gallery example")
# ?example=<image_id> in the URL preselects a gallery example (shareable demo links, screenshots)
requested = st.query_params.get("example")
matches = gallery.index[gallery["image_id"] == requested] if requested else []
choice = st.sidebar.selectbox("Example", list(gallery.index), format_func=example_label, label_visibility="collapsed",
                              index=list(gallery.index).index(matches[0]) if len(matches) else 0)
example_note = st.sidebar.empty()  # filled below, so the note sits directly under the example list
st.sidebar.subheader("Or upload your own photo")
upload = st.sidebar.file_uploader(
    "Photo (JPG, PNG or WebP)", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed",
    help="An uploaded photo is used instead of the gallery example. Remove it (×) to go back to the gallery.",
)

if upload is not None:
    meta = None
    data, name = upload.getvalue(), upload.name
    example_note.caption("Not used while a photo is uploaded – remove it (×) below to go back to the gallery.")
else:
    meta = gallery.loc[choice].to_dict()
    data, name = Path(meta["path"]).read_bytes(), Path(meta["path"]).name
    example_note.caption(f"**Why this example:** {meta['reason']}")

if missing:
    st.sidebar.warning(f"{len(missing)} Pokémon images are missing; some pictures may not show.")

try:
    img = open_image(data)
except ValueError as error:
    st.error(f"{error} Please upload a JPG, PNG or WebP image.")
    st.stop()
key = image_key(data)


# --- Main area ---------------------------------------------------------------------------

tab_explain, tab_triplet, tab_model, tab_global, tab_about = st.tabs(
    ["🔍 Explanation", "🎨 Same photo, 3 versions", "🧠 Inside the model", "🌍 Global Evidence & Outliers", "ℹ️ About / data sources"]
)

with tab_explain:
    with st.spinner("Asking the model …"):
        guesses = compute_top(data, key)

    labels = [label for label, _ in guesses]
    target_key = f"target_{key}"
    # The guess selector sits at the bottom of this section (it controls the sections below),
    # so the chart above it reads the current selection from the session state.
    target = st.session_state.get(target_key, labels[0])
    if target not in labels:
        target = labels[0]
    nearest12 = compute_neighbours(data, key, FINAL_LAYER)
    similarity = float(nearest12["similarity"].iloc[0])

    col_img, col_sim, col_top = st.columns([1, 1, 1.3])
    with col_img:
        st.subheader("Your image")
        st.image(img, width="stretch")
        if meta:
            st.caption(f"Gallery: {CATEGORY_NAMES.get(meta['category'], meta['category'])} · true animal: **{meta['true_label']}**")
    with col_sim:
        st.markdown(
            f"""
<div style="text-align:center; padding-top:2.2rem">
  <div style="font-size:1.05rem; color:{INK}">Similarity to the nearest<br>real Pokémon image</div>
  <div style="font-size:4.2rem; font-weight:700; line-height:1.15; color:{SERIES_COLOURS[0]}">{similarity:.2f}</div>
  <div style="font-size:0.95rem; color:{INK}">nearest: <b>{nearest12['label'].iloc[0]}</b></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.caption(
            f"On a scale from 0 (nothing alike) to 1 (identical), this image is **{likeness_text(similarity)}**. "
            "For comparison: real Pokémon ≈ 0.9, confidently mistaken animals ≈ 0.75, unsure animals ≈ 0.3."
        )
    with col_top:
        st.subheader("The model's top guesses")
        st.caption(
            "The model only knows 1,025 Pokémon, so it *always* answers with a Pokémon – even for a cow. "
            "The percentages show how sure it is. A low top value means the model is unsure."
        )
        show_figure(top_guesses_figure(guesses, target))

    col_choice, col_picture = st.columns([3, 1])
    with col_choice:
        target = st.radio(
            "**Which guess should we explain?** The sections below show the explanation for this Pokémon.",
            labels,
            index=labels.index(target),
            format_func=lambda label: f"{label} ({dict(guesses)[label]:.0%})",
            horizontal=True,
            key=target_key,
        )
        st.caption("Compare the picture with your image: does the guess make sense?")
    with col_picture:
        # A picture of the selected Pokémon (starts with the top guess)
        picture = pokemon_image(target)
        if picture:
            st.image(picture, caption=target, width=170)
        else:
            st.caption(f"**{target}** – no image of this Pokémon in the dataset.")

    st.divider()
    with st.spinner(f"Finding out where the model looks for '{target}' …"):
        occ = compute_occlusion(data, key, target)
    # Three rows spanning both halves, so the two images always start on the same line:
    # 1) headings + explanations, 2) both sliders, 3) the two images
    col_cam_text, col_occ_text = st.columns(2)
    with col_cam_text:
        st.subheader("Where it looks")
        st.caption(
            f"Bright areas are the parts of the image that speak most for **{target}** inside the model "
            "(method: Grad-CAM). Dark areas hardly matter for this answer. Colour scale: none → strong."
        )
    with col_occ_text:
        st.subheader("Where hiding hurts")
        st.caption(
            f"We cover one square of the image at a time with grey and check how much **less sure** the model "
            f"becomes about {target} (method: occlusion). Bright = covering this part hurts the answer most."
        )
    col_block, col_opacity = st.columns(2)
    with col_block:
        block = st.select_slider(
            "Block of the model to look into", options=list(range(1, 13)), value=DEFAULT_BLOCK,
            help="The model has 12 blocks. Block 10 is our default; the 'Inside the model' tab compares all blocks.",
        )
    with col_opacity:
        opacity = st.slider(
            "Heatmap strength – how strongly the colours cover your photo", 0.2, 0.9, 0.5, 0.05,
            help="Only changes the drawing, not the result. Lower it to see the photo underneath better.",
        )
    cam = compute_cam(data, key, target, block)
    agree = agreement(cam, occ)
    col_cam, col_occ = st.columns(2)
    with col_cam:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        show_saliency(img, cam, "grad_cam", ax=ax, alpha=opacity, bar_label=False,
                      title=f"Block {block} · {target} ({cam['probability']:.0%})")
        fig.tight_layout()
        show_figure(fig)
    with col_occ:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        show_saliency(img, occ, "occlusion", ax=ax, alpha=opacity, bar_label=False, title=f"Hiding squares · {target}")
        fig.tight_layout()
        show_figure(fig)
    st.caption(
        f"**Do both methods agree?** Agreement score for block {block}: {agree:.2f} (1 = same regions, 0 = unrelated). "
        "If they agree, the highlighted regions are more trustworthy. Covering a single square rarely changes "
        "the answer for real Pokémon – the model uses the whole figure."
    )

    st.divider()
    st.subheader("Most similar Pokémon images")
    st.caption(
        "Inside the model, every image becomes a long list of numbers. These Pokémon images have the most similar "
        "numbers to yours, so to the model they *look alike*. Mistakes often come from Pokémon designed after the "
        "same animal (e.g. Bouffalant is a bison)."
    )
    col_slider, col_layers = st.columns([1, 1.6])
    with col_slider:
        layer = st.slider(
            "Compare at layer", 1, 12, FINAL_LAYER,
            help="Layer 12 is what the model's final answer is based on.",
        )
    with col_layers:
        st.markdown(
            "**What is a layer?** The model looks at your image in 12 steps (layers), each building on the one "
            "before. As a rough rule for image models: **early layers (1–4)** react to simple things such as "
            "colours, edges and fur texture; **middle layers (5–8)** combine them into parts such as horns, eyes "
            "or legs; **late layers (9–12)** combine the parts into *which Pokémon is this?*. Slide to earlier "
            "layers to see which Pokémon look similar in colour and texture rather than in kind."
        )
        st.caption("This is the typical picture for image models, not a strict rule for every layer. In layers 1–2 "
                   "all Pokémon look almost equally similar to the model, so the 'most similar' ones there are close to chance.")
    with st.spinner("Searching 2,503 Pokémon images …"):
        nearest = compute_neighbours(data, key, layer)
    fig, axes = plt.subplots(1, len(nearest) + 1, figsize=(2.4 * (len(nearest) + 1), 2.9))
    show_neighbours(img, nearest, REPO_ROOT, "Your image", axes=axes)
    fig.tight_layout()
    show_figure(fig)

    st.divider()
    st.subheader("This looks like that")
    with st.spinner("Comparing image regions …"):
        regions = compute_regions(data, key, target)
    st.caption(
        f"The green square in your image is the spot that speaks most for **{target}**. On the right are the spots "
        "in Pokémon images that the model finds most similar to it – e.g. a cow's horn next to Bouffalant's horn. "
        f"Searched: the most similar Pokémon images plus all images of {', '.join(regions['candidates']['classes'])}."
    )
    fig, axes = plt.subplots(1, len(regions["matches"]) + 1, figsize=(2.4 * (len(regions["matches"]) + 1), 2.9))
    show_region_matches(img, regions, REPO_ROOT, axes=axes)
    fig.tight_layout()
    show_figure(fig)


with tab_triplet:
    if not meta or not meta.get("group_id"):
        st.info(
            "This view compares the **same photo in three versions**: original, background removed and cartoonized. "
            "Pick a gallery example of type *Same photo, 3 versions* in the sidebar."
        )
    else:
        members = gallery[gallery["group_id"] == meta["group_id"]].sort_values("source_dataset", key=lambda s: s.map(
            {"am2k_original": 0, "am2k_bg_removed": 1, "am2k_bg_removed_cartoonized": 2}))
        common = members[members["source_dataset"] == "am2k_bg_removed"]["predicted_label"].iloc[0]
        st.subheader(f"Same photo, three versions – does the model still see {common}?")
        st.caption(
            f"Each heatmap shows where the model looks for **{common}** (its answer for the background-removed "
            "version). If the answer survives cartoonizing, the model relies on the *shape*; if it disappears, it "
            "relied on *texture* such as fur, which the cartoon filter flattens."
        )
        columns = st.columns(3)
        version_names = {"am2k_original": "Original photo", "am2k_bg_removed": "Background removed", "am2k_bg_removed_cartoonized": "Cartoonized"}
        member_rows = members.to_dict("records")
        member_bytes = [Path(row["path"]).read_bytes() for row in member_rows]
        member_imgs = [open_image(b) for b in member_bytes]
        # The background-removed versions are cropped to the animal, so the three files have
        # different shapes; show all of them in frames of the widest shape.
        frame_aspect = max(im.width / im.height for im in member_imgs)
        st.caption(
            "Note: the background-removed and cartoonized versions are also cropped to the animal, so the animal "
            "appears larger there. The frames below are padded to the same shape."
        )
        for column, row, member_data, member_img in zip(columns, member_rows, member_bytes, member_imgs):
            member_key = image_key(member_data)
            with column:
                st.markdown(f"**{version_names.get(row['source_dataset'], row['source_dataset'])}**")
                top_label, top_p = compute_top(member_data, member_key)[0]
                st.markdown(f"Top guess: **{top_label}** ({top_p:.0%})")
                member_cam = compute_cam(member_data, member_key, common, DEFAULT_BLOCK)
                fig, ax = plt.subplots(figsize=(4, 3.6))
                show_saliency(member_img, member_cam, "grad_cam", ax=ax, alpha=opacity,
                              title=f"Where it looks for {common} ({member_cam['probability']:.0%})", legend=False)
                letterbox(ax, member_img.width, member_img.height, frame_aspect)
                fig.tight_layout()
                show_figure(fig)
                member_nearest = compute_neighbours(member_data, member_key, FINAL_LAYER, k=3)
                st.caption("Most similar Pokémon: " + ", ".join(
                    f"{r.label} ({r.similarity:.2f})" for r in member_nearest.itertuples()))
                st.image([str(REPO_ROOT / p) for p in member_nearest["image_path"]], width=90)


with tab_model:
    st.subheader(f"Inside the model – how does the answer '{target}' form?")
    st.caption(f"Everything here refers to your image and the Pokémon selected above (**{target}**).")
    with st.spinner("Looking into all 12 blocks …"):
        layers = compute_layers(data, key, target)
    reference = load_layer_reference()
    nearest = layers["nearest"]
    stable = nearest["stable_from"]

    st.markdown("#### 1. How the model works")
    show_figure(show_model_diagram(highlight_block=DEFAULT_BLOCK, stable_from=stable))
    col_early, col_middle, col_late = st.columns(3)
    col_early.markdown("**Early blocks (1–4)** react to simple, local things: colours, edges, fur or skin texture.")
    col_middle.markdown("**Middle blocks (5–8)** combine these into parts: horns, eyes, legs, wings.")
    col_late.markdown("**Late blocks (9–12)** combine the parts into *which Pokémon is this?*; the summary after "
                      "block 12 is turned into probabilities for all 1,025 Pokémon.")
    st.caption("This is the typical picture for image models, not a strict rule for every block. The image is cut "
               "into 196 squares (patches) of 16 × 16 pixels; every block lets all patches exchange information.")

    st.markdown("#### 2. Where each block looks")
    st.caption(f"Grad-CAM for **{target}** in every block. Early blocks often light up small details everywhere; "
               f"later blocks focus on the parts that decide the answer. Block {DEFAULT_BLOCK} (framed) is the default "
               "in the Explanation tab.")
    show_figure(show_block_maps(img, layers["blocks"], alpha=opacity, highlight_block=DEFAULT_BLOCK))

    st.markdown("#### 3. Which block gives the most trustworthy map?")
    col_agree, col_outlier = st.columns(2)
    with col_agree:
        show_figure(show_block_agreement(layers["agreement"], reference, highlight_block=DEFAULT_BLOCK))
        st.caption(
            "How well each block's map agrees with 'where hiding hurts' (1 = same regions). Blue: your image; grey: "
            "median and middle half over our 25 gallery images. **Honest reading:** blocks 3–11 agree similarly "
            "(block 8 slightly highest); the first blocks and the last block agree clearly less. We use block 10 by "
            "default because 'this looks like that' matches meaningful parts there (horn ↔ horn). Agreement shows "
            "where our *explanation* is trustworthy – it does **not** prove that the model decides in that block."
        )
    with col_outlier:
        show_figure(show_outlier_profile(layers["outliers"], reference))
        st.caption(
            "In the middle of the model a few patches get extreme values – up to ~35× a typical patch, strongest "
            "around layers 6–8. Such 'outlier tokens' are a known effect in Vision Transformers and often sit on "
            "unimportant background; they can make some blocks' maps noisy. This is a measurement, not a full explanation."
        )

    st.markdown(f"#### 4. When does it become {nearest['prediction']}?")
    if stable:
        st.markdown(f"From **layer {stable}** on, the most similar Pokémon image is already **{nearest['prediction']}** "
                    "– the model's final answer (framed in orange).")
    else:
        st.markdown(f"The most similar Pokémon never settles on the final answer **{nearest['prediction']}** – the "
                    "model stays unsure all the way through.")
    show_figure(show_nearest_per_layer(nearest, REPO_ROOT))
    st.caption("The most similar Pokémon image at each layer. In the first layers all Pokémon look almost equally "
               "similar to the model (faded: 'all Pokémon look alike here'), so the 'most similar' one is close to chance.")


with tab_global:
    render_global_attribution(model, processor, bank, gallery, REPO_ROOT)


with tab_about:
    info = load_meta()
    st.subheader("About this dashboard")
    st.markdown(
        f"""
A university project (JKU Linz, *AI and Visualisation*, team Vis-AI-Vis) on why an image classifier trained only on
Pokémon confidently mistakes some real animals for Pokémon. The model is a Vision Transformer that knows
{info.get('n_pokemon_images', 2503):,} Pokémon images of 1,025 Pokémon; it was **not** trained by us.

**How the explanations work**
- *Where it looks* – Grad-CAM on block 10 of the model's 12 blocks, one value per 16 × 16 pixel patch.
- *Where hiding hurts* – occlusion: 64 px grey squares, measured as the drop in the model's (log-)confidence.
- *Most similar Pokémon* – cosine similarity of the model's internal image representation (CLS token) at the chosen layer.
- *This looks like that* – similarity of individual 16 × 16 patches at block 10; white background is ignored.
"""
    )
    st.subheader("Data sources and credits")
    st.markdown(
        """
- **Pokémon images:** [Pokémon Image Dataset](https://www.kaggle.com/datasets/hlrhegemony/pokemon-image-dataset) by hlrhegemony on Kaggle – downloaded at runtime, not stored in this app's repository.
- **Animal photos (gallery examples):** [Animal Image Dataset – 90 different animals](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals) (Kaggle) and [AM-2k](https://github.com/JizhiziLi/GFM) (MIT license; background-removed and cartoon versions made by us). AM-2k citation: Li, Jizhizi, Jing Zhang, Stephen J. Maybank and Dacheng Tao. *Bridging Composite and Real: Towards End-to-end Deep Image Matting.* IJCV, 2021. Copyright of the photos belongs to their original owners.
- **Model:** [skshmjn/Pokemon-classifier-gen9-1025](https://huggingface.co/skshmjn/Pokemon-classifier-gen9-1025) on Hugging Face (ViT-base, ImageNet-21k pre-training).
- **Pokémon** and all related names and images are trademarks and © of **Nintendo / Creatures Inc. / Game Freak**. This is a non-commercial educational project, not affiliated with or endorsed by them.
"""
    )
    st.caption(f"Model: {info.get('model', MODEL_ID)} · Pokémon representations created {info.get('created', '?')}")
