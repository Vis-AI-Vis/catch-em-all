import matplotlib.pyplot as plt
import numpy as np

# Categorical colours in fixed order: one per dataset
SERIES_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SERIES_MARKERS = ["o", "^", "s", "D"]  # second encoding, so colour is not the only cue
INK = "#3d3d3a"
GRID = "#e1e0d9"


def visualise_confidence_vs_entropy(dfs, save_path=None):
    """
    Scatter plot of the highest confidence vs. the normalized entropy of each prediction.

    dfs: dict mapping dataset name -> predictions DataFrame
         (needs the columns "confidence" and "entropy_norm")
    """
    if len(dfs) > len(SERIES_COLOURS):
        raise ValueError(
            f"At most {len(SERIES_COLOURS)} datasets can be plotted at once"
        )

    fig, ax = plt.subplots(figsize=(7, 6))

    for (name, df), colour, marker in zip(dfs.items(), SERIES_COLOURS, SERIES_MARKERS):
        ax.scatter(
            df["confidence"],
            df["entropy_norm"],
            s=12,
            c=colour,
            marker=marker,
            alpha=0.4,
            linewidths=0,
            label=f"{name} (n={len(df)})",
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Highest confidence (max. softmax probability)", color=INK)
    ax.set_ylabel("Normalized entropy (0 = certain, 1 = uniform)", color=INK)
    ax.set_title("Confidence vs. normalized entropy of the predictions", color=INK)

    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK)

    legend = ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    for handle in legend.legend_handles:
        handle.set_alpha(1)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()


# Plotly marker symbols matching SERIES_MARKERS
PLOTLY_SYMBOLS = ["circle", "triangle-up", "square", "diamond"]


# Same shapes as text glyphs, used next to the dropdown labels
SYMBOL_GLYPHS = ["●", "▲", "■", "◆"]


def _trace_data(df):
    """x, y and tooltip data (image, true label, predicted label) of a predictions DataFrame."""
    from pathlib import Path

    n = len(df)
    # "<folder>/<file>", e.g. "Abra/0.jpg" - enough to find the image again
    image = (
        df["image_path"].map(lambda p: "/".join(Path(p).parts[-2:]))
        if "image_path" in df
        else [""] * n
    )
    true_label = df["true_label"] if "true_label" in df else [""] * n
    predicted_label = df["predicted_label"] if "predicted_label" in df else [""] * n
    return (
        df["confidence"].tolist(),
        df["entropy_norm"].tolist(),
        [list(row) for row in zip(image, true_label, predicted_label)],
    )


def visualise_confidence_vs_entropy_interactive(dfs, filterable=(), save_path=None):
    """
    Interactive (Plotly) version of visualise_confidence_vs_entropy.

    Hover a point to see the image, true and predicted label; click a legend entry
    to hide/show a dataset (double-click to isolate it); drag to zoom.

    dfs: dict mapping dataset name -> predictions DataFrame
         (needs "confidence" and "entropy_norm"; "image_path", "true_label" and
         "predicted_label" are shown in the tooltip if present)
    filterable: names of datasets that get a dropdown above the chart to show
         only one class ("true_label"), e.g. a single animal
    save_path: optional .html file to save a standalone interactive version
    """
    import plotly.graph_objects as go

    if len(dfs) > len(SERIES_COLOURS):
        raise ValueError(
            f"At most {len(SERIES_COLOURS)} datasets can be plotted at once"
        )
    unknown = set(filterable) - set(dfs)
    if unknown:
        raise ValueError(f"Unknown datasets in filterable: {sorted(unknown)}")

    fig = go.Figure()
    dropdowns = []

    for index, ((name, df), colour, symbol, glyph) in enumerate(
        zip(dfs.items(), SERIES_COLOURS, PLOTLY_SYMBOLS, SYMBOL_GLYPHS)
    ):
        n = len(df)
        x, y, customdata = _trace_data(df)

        if name in filterable:
            # One button per class; each only restyles this dataset's trace
            buttons = [
                dict(
                    label=f"All ({n})",
                    method="restyle",
                    args=[
                        {"x": [x], "y": [y], "customdata": [customdata],
                         "name": f"{name} (n={n})"},
                        [index],
                    ],
                )
            ]
            for label, group in sorted(df.groupby("true_label"), key=lambda g: str(g[0])):
                gx, gy, gcustom = _trace_data(group)
                buttons.append(
                    dict(
                        label=f"{label} ({len(group)})",
                        method="restyle",
                        args=[
                            {"x": [gx], "y": [gy], "customdata": [gcustom],
                             "name": f"{name}: {label} (n={len(group)})"},
                            [index],
                        ],
                    )
                )
            dropdowns.append((name, colour, glyph, buttons))

        fig.add_trace(
            go.Scattergl(  # WebGL: stays smooth with thousands of points
                x=x,
                y=y,
                mode="markers",
                name=f"{name} (n={n})",
                marker=dict(
                    color=colour, symbol=symbol, size=6, opacity=0.45, line_width=0
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>confidence %{x:.3f}</b> · entropy %{y:.3f}<br>"
                    "predicted: %{customdata[2]}<br>"
                    "true: %{customdata[1]}<br>"
                    "<span style='color:#73726c'>%{customdata[0]}</span>"
                    f"<extra>{name}</extra>"
                ),
            )
        )

    axis_style = dict(
        range=[0, 1],
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        color=INK,
    )
    fig.update_layout(
        title=dict(
            text="Confidence vs. normalized entropy of the predictions",
            font_color=INK,
            y=0.98,  # pinned to the top, above the dropdown row
            yref="container",
            yanchor="top",
        ),
        xaxis=dict(
            title="Highest confidence (max. softmax probability)",
            constrain="domain",  # keep 0-1 instead of widening to fill the plot
            **axis_style,
        ),
        yaxis=dict(
            title="Normalized entropy (0 = certain, 1 = uniform)",
            scaleanchor="x",  # equal aspect, like the static version
            **axis_style,
        ),
        legend=dict(
            x=1,
            y=1,
            xanchor="right",
            bgcolor="rgba(255,255,255,0.8)",
            font_color=INK,
            itemsizing="constant",
        ),  # full-size legend markers despite small points
        hovermode="closest",  # nearest point, not only exact hits
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=800,
        height=760 if dropdowns else 700,
        # Room for the row of dropdowns between title and plot
        margin=dict(l=70, r=30, t=140 if dropdowns else 60, b=60),
    )

    # Dropdowns in one row above the plot, each with its dataset name as label
    slot = 1 / max(len(dropdowns), 1)
    fig.update_layout(
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                active=0,
                showactive=True,
                x=i * slot,
                xanchor="left",
                y=1.14,
                yanchor="top",
                pad=dict(t=4),
                bgcolor="white",
                bordercolor=GRID,
                font=dict(color=INK, size=12),
            )
            for i, (_, _, _, buttons) in enumerate(dropdowns)
        ],
        annotations=[
            dict(
                text=f"<span style='color:{colour}'>{glyph}</span> {name}",
                x=i * slot,
                xanchor="left",
                y=1.14,
                yanchor="bottom",
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(color=INK, size=12),
            )
            for i, (name, colour, glyph, _) in enumerate(dropdowns)
        ],
    )

    if save_path is not None:
        fig.write_html(save_path, include_plotlyjs="cdn")
    fig.show()
    return fig


def show_image_grid(paths, titles=None, ncols=6, thumb_size=2.2, suptitle=None, save_path=None):
    """
    Thumbnails of images in a grid, each with an optional (multi-line) title.

    paths: image files; titles: one string per image (e.g. "cattle -> Bouffalant\\n0.93")
    """
    from PIL import Image

    paths = list(paths)
    if not paths:
        print("No images to show")
        return
    titles = list(titles) if titles is not None else [""] * len(paths)
    ncols = min(ncols, len(paths))
    nrows = -(-len(paths) // ncols)  # ceiling division
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * thumb_size, nrows * (thumb_size + 0.5)),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, path, title in zip(axes.flat, paths, titles):
        with Image.open(path) as img:
            img.thumbnail((256, 256))
            ax.imshow(img.convert("RGB"))
        ax.set_title(title, fontsize=8, color=INK)
    if suptitle:
        fig.suptitle(suptitle, color=INK)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120)
    plt.show()


# --- Phase II: saliency overlays ----------------------------------------------------

SALIENCY_CMAP = "inferno"
METHOD_NAMES = {"grad_cam": "Grad-CAM", "occlusion": "Occlusion"}


def _saliency_legend(fig, mappable, ax, method, label, bar_label=True):
    """Colour bar with a plain-language explanation of the colour scale."""
    bar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, colors=INK)
    if method == "grad_cam":
        bar.set_ticks([0, 1])
        bar.set_ticklabels(["none", "strong"])
        if bar_label:
            bar.set_label(f"How much this region\nspeaks for '{label}'", fontsize=7, color=INK)
    else:
        # Occlusion: drop in log-probability (or probability), see occlusion()
        lo, hi = mappable.get_clim()
        bar.set_ticks([lo, hi])
        bar.set_ticklabels(["no change", f"{hi:.2g}"])
        if bar_label:
            bar.set_label(
                f"How much less sure the model is\nof '{label}' when this region is hidden",
                fontsize=7,
                color=INK,
            )


def show_saliency(image, result, method="grad_cam", ax=None, alpha=0.5, vmax=None, title=None, legend=True, bar_label=True):
    """
    Saliency map as a semi-transparent overlay on the image.

    image: PIL image; result: dict from grad_cam() or occlusion()
    vmax: upper end of the colour scale (use the same value to compare several images)
    """
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(4.5, 4))
    fig = ax.figure
    heat = result["map"]
    if vmax is None:
        vmax = 1.0 if method == "grad_cam" else max(float(heat.max()), 1e-6)
    ax.imshow(image)
    mappable = ax.imshow(heat, cmap=SALIENCY_CMAP, alpha=alpha, vmin=0, vmax=vmax)
    ax.axis("off")
    if title is None:
        title = f"{METHOD_NAMES[method]}: {result['label']} ({result['probability']:.0%})"
    ax.set_title(title, fontsize=9, color=INK)
    if legend:
        _saliency_legend(fig, mappable, ax, method, result["label"], bar_label)
    if own_figure:
        fig.tight_layout()
        plt.show()


def show_saliency_row(images, results, method="grad_cam", titles=None, suptitle=None, size=3.2):
    """Several images side by side with the same colour scale (e.g. a style triplet)."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(n * size + 0.8, size + 0.6), squeeze=False)
    vmax = 1.0 if method == "grad_cam" else max(max(float(r["map"].max()) for r in results), 1e-6)
    titles = titles or [None] * n
    for i, (ax, img, res, title) in enumerate(zip(axes[0], images, results, titles)):
        show_saliency(img, res, method, ax=ax, vmax=vmax, title=title, legend=(i == n - 1))
    if suptitle:
        fig.suptitle(suptitle, color=INK)
    fig.tight_layout()
    plt.show()


# --- Phase II: example-based explanations ------------------------------------------

MATCH_COLOUR = "#1baf7a"


def _show_thumb(ax, path_or_img, title, box=None):
    from PIL import Image

    img = Image.open(path_or_img).convert("RGB") if not hasattr(path_or_img, "size") else path_or_img
    ax.imshow(img)
    if box is not None:
        x0, y0, x1, y1 = box
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2.5, ec=MATCH_COLOUR))
    ax.set_title(title, fontsize=8, color=INK)
    ax.axis("off")


def show_neighbours(image, nbrs, repo_root, title=None, axes=None):
    """The query image followed by its nearest Pokémon images (DataFrame from neighbours())."""
    own = axes is None
    if own:
        fig, axes = plt.subplots(1, len(nbrs) + 1, figsize=(2.3 * (len(nbrs) + 1), 2.8))
    _show_thumb(axes[0], image, title or "Input")
    for ax, r in zip(axes[1:], nbrs.itertuples()):
        _show_thumb(ax, repo_root / r.image_path, f"{r.rank}. {r.label}\nsimilarity {r.similarity:.2f}")
    if own:
        axes[0].figure.suptitle(f"Most similar Pokémon images (layer {nbrs['layer'].iloc[0]})", color=INK, fontsize=10)
        axes[0].figure.tight_layout()
        plt.show()


def show_region_matches(image, matches, repo_root, axes=None):
    """'This looks like that': the query region and the most similar Pokémon image regions."""
    rows = matches["matches"]
    own = axes is None
    if own:
        fig, axes = plt.subplots(1, len(rows) + 1, figsize=(2.3 * (len(rows) + 1), 2.8))
    _show_thumb(axes[0], image, "This region ...", matches["region_box"])
    for ax, r in zip(axes[1:], rows.itertuples()):
        _show_thumb(ax, repo_root / r.image_path, f"... looks like this\n{r.label} ({r.similarity:.2f})", r.box)
    if own:
        c = matches["candidates"]
        axes[0].figure.suptitle(
            f"'This looks like that' (searched {c['n_images']} images: nearest neighbours + {', '.join(c['classes'])})",
            color=INK, fontsize=10,
        )
        axes[0].figure.tight_layout()
        plt.show()


def show_explanation(expl, repo_root, save_path=None, show=True):
    """
    Combined view of explain_image(): input + top-k, Grad-CAM, occlusion (row 1),
    nearest Pokémon neighbours (row 2), 'this looks like that' region matches (row 3).
    """
    k = len(expl["neighbours"])
    fig = plt.figure(figsize=(max(2.6 * (k + 1), 16), 10))
    grid = fig.add_gridspec(3, k + 1, height_ratios=[1.25, 1, 1])
    top = grid[0, :].subgridspec(1, 4, width_ratios=[1, 1.1, 1.15, 1.15], wspace=0.55)

    ax = fig.add_subplot(top[0])
    _show_thumb(ax, expl["image"], "Input")
    ax = fig.add_subplot(top[1])
    labels = [label for label, _ in expl["top_k"]][::-1]
    probs = [p for _, p in expl["top_k"]][::-1]
    ax.barh(labels, probs, color=SERIES_COLOURS[0])
    for y, p in enumerate(probs):
        ax.text(min(p + 0.02, 0.8), y, f"{p:.0%}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_title("Model's top guesses", fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    show_saliency(expl["image"], expl["grad_cam"], "grad_cam", ax=fig.add_subplot(top[2]), title="Where it looks (Grad-CAM)")
    show_saliency(
        expl["image"], expl["occlusion"], "occlusion", ax=fig.add_subplot(top[3]),
        title=f"Where hiding hurts (occlusion)\nagreement {expl['agreement']:.2f}",
    )

    show_neighbours(
        expl["image"], expl["neighbours"], repo_root, "Most similar\nPokémon images →",
        axes=[fig.add_subplot(grid[1, i]) for i in range(k + 1)],
    )
    m = expl["region_matches"]
    show_region_matches(expl["image"], m, repo_root, axes=[fig.add_subplot(grid[2, i]) for i in range(len(m["matches"]) + 1)])

    meta = expl.get("meta") or {}
    heading = f"{meta.get('true_label', '')} → {expl['top_k'][0][0]} ({expl['top_k'][0][1]:.0%})"
    if meta.get("category"):
        heading += f"   ·   gallery: {meta['category']} {meta.get('group_id', '')}"
    fig.suptitle(heading.strip(" →"), color=INK, fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=110)
    if show:
        plt.show()
    else:
        plt.close(fig)


# --- Phase II: inside the model (layer view) -------------------------------------------

STAGE_COLOURS = {"early": "#9ec5ef", "middle": "#5a9be0", "late": "#2a5fa8"}
HIGHLIGHT = "#eb6834"


def _stage(block):
    return "early" if block <= 4 else "middle" if block <= 8 else "late"


def show_model_diagram(highlight_block=10, stable_from=None, ax=None):
    """
    The Vision Transformer as a pipeline: image -> 196 patches -> 12 blocks -> summary ->
    1,025 Pokémon. Blocks are coloured early/middle/late; highlight_block is outlined and
    the blocks from stable_from on are marked with a dot ("answer already formed").
    Returns the figure.
    """
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(13, 2.6))
    fig = ax.figure
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(x, w, text, colour, edge=INK, lw=1, fontcolour=INK, size=9):
        ax.add_patch(plt.Rectangle((x, 1.2), w, 1.6, facecolor=colour, edgecolor=edge, lw=lw))
        ax.text(x + w / 2, 2.0, text, ha="center", va="center", fontsize=size, color=fontcolour)

    def arrow(x0, x1):
        ax.annotate("", xy=(x1, 2.0), xytext=(x0, 2.0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))

    box(0, 2.2, "Your\nimage", "white")
    arrow(2.2, 2.9)
    box(2.9, 2.4, "196 patches\n(16×16 px)", "#eeeeea")
    arrow(5.3, 5.9)
    for b in range(1, 13):
        x = 5.9 + (b - 1) * 1.15
        edge, lw = (HIGHLIGHT, 2.5) if b == highlight_block else (INK, 0.8)
        box(x, 1.0, str(b), STAGE_COLOURS[_stage(b)], edge=edge, lw=lw,
            fontcolour="white" if _stage(b) == "late" else INK)
        if stable_from is not None and b >= stable_from:
            ax.plot(x + 0.5, 3.15, "o", color=HIGHLIGHT, ms=5)
    arrow(5.9 + 12 * 1.15 - 0.15, 20.3)
    box(20.3, 2.2, "Summary\n(CLS token)", "#eeeeea")
    arrow(22.5, 23.1)
    box(23.1, 2.8, "1,025 Pokémon\n(probabilities)", "white")
    for stage, x0, x1 in [("early blocks 1–4", 1, 4), ("middle blocks 5–8", 5, 8), ("late blocks 9–12", 9, 12)]:
        xa, xb = 5.9 + (x0 - 1) * 1.15, 5.9 + (x1 - 1) * 1.15 + 1.0
        ax.text((xa + xb) / 2, 0.75, stage, ha="center", fontsize=8, color=INK)
    ax.text(5.9 + (highlight_block - 1) * 1.15 + 0.5, 0.3, f"▲ block {highlight_block}", ha="center",
            fontsize=8, color=HIGHLIGHT)
    if stable_from is not None:
        ax.text(5.8, 3.15, "● = nearest Pokémon is already the final answer", ha="right", va="center",
                fontsize=8, color=HIGHLIGHT)
    if own:
        fig.tight_layout()
    return fig


def show_block_maps(image, all_blocks, alpha=0.5, highlight_block=10, axes=None):
    """Grad-CAM of all 12 blocks (dict from grad_cam_all_blocks) in a 2 x 6 grid. Returns the figure."""
    own = axes is None
    if own:
        fig, axes = plt.subplots(2, 6, figsize=(14, 5.2))
    axes = list(np.asarray(axes).ravel())
    for ax, block in zip(axes, range(1, 13)):
        ax.imshow(image)
        ax.imshow(all_blocks["maps"][block], cmap=SALIENCY_CMAP, alpha=alpha, vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        colour = HIGHLIGHT if block == highlight_block else INK
        for spine in ax.spines.values():
            spine.set_visible(block == highlight_block)
            spine.set_color(HIGHLIGHT)
            spine.set_linewidth(3)
        ax.set_title(f"Block {block} ({_stage(block)})", fontsize=9, color=colour)
    fig = axes[0].figure
    if own:
        fig.suptitle(f"Where each block looks for '{all_blocks['label']}'", color=INK)
        fig.tight_layout()
    return fig


def show_block_agreement(agreement, reference=None, highlight_block=10, ax=None):
    """
    Agreement of each block's Grad-CAM with occlusion: this image (line) and the gallery
    median with quartile band (reference from layer_reference.json). Returns the figure.
    """
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
    fig = ax.figure
    blocks = list(range(1, 13))
    if reference is not None:
        ref = reference["agreement"]
        ax.fill_between(blocks, ref["q25"], ref["q75"], color=GRID, alpha=0.9, lw=0, label="gallery: middle half")
        ax.plot(blocks, ref["median"], color="#8a8a85", lw=2, ls="--", label=f"gallery median ({reference['n_images']} images)")
    ax.plot(blocks, [agreement[b] for b in blocks], "o-", color=SERIES_COLOURS[0], lw=2, label="this image")
    ax.axvline(highlight_block, color=HIGHLIGHT, lw=1.5, alpha=0.8)
    ax.text(highlight_block + 0.15, 0.95, f"block {highlight_block}", color=HIGHLIGHT,
            fontsize=8, va="top", transform=ax.get_xaxis_transform())
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(blocks)
    ax.set_xlabel("Block", color=INK)
    ax.set_ylabel("Agreement with occlusion", color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    if own:
        fig.tight_layout()
    return fig


def show_outlier_profile(profile, reference=None, ax=None):
    """How far the most extreme patch tokens stand out per layer (DataFrame from outlier_profile)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
    fig = ax.figure
    colours = [STAGE_COLOURS[_stage(b)] for b in profile["layer"]]
    ax.bar(profile["layer"], profile["ratio"], color=colours, label="this image")
    if reference is not None:
        ax.plot(reference["blocks"], reference["outlier_ratio"]["median"], "--", color="#8a8a85", lw=2, label="gallery median")
    ax.set_xticks(list(profile["layer"]))
    ax.set_xlabel("Layer", color=INK)
    ax.set_ylabel("Strongest patch / typical patch", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    if own:
        fig.tight_layout()
    return fig


def show_nearest_per_layer(nearest, repo_root, axes=None):
    """The nearest Pokémon image at each layer (dict from nearest_per_layer); layers from
    which the answer is stable are framed. Returns the figure."""
    table, stable = nearest["table"], nearest["stable_from"]
    own = axes is None
    if own:
        fig, axes = plt.subplots(2, 6, figsize=(14, 5.4))
    axes = list(np.asarray(axes).ravel())
    from PIL import Image

    for ax, row in zip(axes, table.itertuples()):
        clear = getattr(row, "stands_out", True)
        ax.imshow(Image.open(repo_root / row.image_path).convert("RGB"), alpha=1.0 if clear else 0.3)
        ax.set_xticks([])
        ax.set_yticks([])
        is_stable = stable is not None and row.layer >= stable
        for spine in ax.spines.values():
            spine.set_visible(is_stable)
            spine.set_color(HIGHLIGHT)
            spine.set_linewidth(3)
        detail = f"stands out by {row.gap_to_median:.2f}" if clear else "all Pokémon look alike here"
        ax.set_title(f"Layer {row.layer}: {row.label}\n({detail})", fontsize=8,
                     color=HIGHLIGHT if is_stable else (INK if clear else "#9a9a95"))
    fig = axes[0].figure
    if own:
        fig.tight_layout()
    return fig
