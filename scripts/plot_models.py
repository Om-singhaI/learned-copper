"""Figures that compare the copper predictors at 128 px and 256 px, drawn from the tracked result files.

    .venv/bin/python scripts/plot_models.py

Reads  docs/results/unet_<split>_<size>.json                      per epoch history of the four UNet runs
       docs/results/baselines_owner_<size>.json                   LightGBM gain by feature
       docs/results/held_out_scores_<size>.json                   scores by board group, from score_held_out.py
       docs/results/route_grid_256_summary.json                   routing, guides computed at 128 px
       docs/results/model_grid_256/route_grid_256_summary.json    routing, guides computed at 256 px
Writes docs/figures/model_training_curves.png   validation IoU and loss by epoch
       docs/figures/model_comparison.png        heuristic, LightGBM and UNet at both sizes
       docs/figures/model_layers.png            the UNet by layer, and its precision and recall
       docs/figures/model_precision_recall.png  precision and recall of the three predictors
       docs/figures/model_context.png           the UNet with the copper of the other nets emptied
       docs/figures/lightgbm_features.png       share of the LightGBM gain by feature
       docs/figures/route_guide_resolution.png  the router with guides from both sizes

No board data is needed. The repository split is the one the code calls the owner split.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
FIGURES = ROOT / "docs/figures"
SIZES = (128, 256)
SPLIT_LABEL = {"owner": "repository split", "random": "random split"}
BLUE = {128: "#9cc3e4", 256: "#1f6fb2"}
COLORS = {"none": "#8c8c8c", "heuristic": "#c9a227", "unet": "#1f6fb2", "oracle": "#2a7f3f"}
LIGHT = {"heuristic": "#e6d28f", "unet": "#9cc3e4"}
MODELS = (("heuristic_owner", "Distance\nheuristic"), ("lightgbm_owner", "LightGBM,\ntuned threshold"), ("unet_owner", "UNet"))
FEATURES = {"d_pad_bbox": "distance to the box around the net's pads", "d_pads_front": "distance to the net's pads, front",
            "d_pads_back": "distance to the net's pads, back", "d_other_copper": "distance to other copper",
            "d_other_pads_front": "distance to other pads, front", "d_other_pads_back": "distance to other pads, back",
            "pos_x": "position x", "pos_y": "position y", "outline": "outline flag"}


def load(name):
    with open(RESULTS / name) as f:
        return json.load(f)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)
    print(f"wrote docs/figures/{name}")


def label_bars(ax, bars, fmt="{:.3f}", pad=0.0, size=8.5):
    for bar in bars:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + pad, fmt.format(v), ha="center", va="bottom", fontsize=size)


def training_curves():
    runs = {(split, size): load(f"unet_{split}_{size}.json") for split in SPLIT_LABEL for size in SIZES}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for (split, size), run in runs.items():
        epochs = [e["epoch"] for e in run["epochs"]]
        iou = [e["val"]["overall"]["iou"] for e in run["epochs"]]
        color = BLUE[size] if split == "owner" else {128: "#e8b98a", 256: "#c8641a"}[size]
        ax.plot(epochs, iou, color=color, lw=1.8, marker="o", ms=3)
        ax.annotate(f"{size} px, {SPLIT_LABEL[split]}: {iou[-1]:.3f}", (epochs[-1], iou[-1]),
                    xytext=(5, 6 if split == "random" else -10), textcoords="offset points", fontsize=8.5, color=color)
    ax.set_xlim(0.5, 41)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("IoU on the validation set", fontsize=9)
    ax.set_title("Validation IoU by epoch, four UNet runs", fontsize=10)
    clean(ax)

    for size in SIZES:
        run = runs[("owner", size)]
        epochs = [e["epoch"] for e in run["epochs"]]
        bx.plot(epochs, [e["train_loss"] for e in run["epochs"]], color=BLUE[size], lw=1.8, ls="--")
        bx.plot(epochs, [e["val"]["loss"] for e in run["epochs"]], color=BLUE[size], lw=1.8, marker="o", ms=3)
        last = run["epochs"][-1]
        bx.annotate(f"{size} px validation", (epochs[-1], last["val"]["loss"]), xytext=(5, 2),
                    textcoords="offset points", fontsize=8.5, color=BLUE[size])
        bx.annotate(f"{size} px training", (epochs[-1], last["train_loss"]), xytext=(5, -9),
                    textcoords="offset points", fontsize=8.5, color=BLUE[size])
    bx.set_xlim(0.5, 38)
    bx.set_ylim(bottom=0.5)
    bx.set_xticks([1, 5, 10, 15, 20, 25, 30])
    bx.set_xlabel("Epoch", fontsize=9)
    bx.set_ylabel("Loss", fontsize=9)
    bx.set_title("Training and validation loss, repository split", fontsize=10)
    clean(bx)
    save(fig, "model_training_curves.png")


def model_comparison(scores):
    models = MODELS
    panels = (("test", "96 test boards"), ("all", "All 168 held out boards"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, (group, title) in zip(axes, panels):
        for k, size in enumerate(SIZES):
            values = [scores[size]["models"][m][group]["overall"]["iou"] for m, _ in models]
            bars = ax.bar([i + (k - 0.5) * 0.38 for i in range(len(models))], values, width=0.36,
                          color=BLUE[size], label=f"{size} px")
            label_bars(ax, bars, pad=0.004)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([name for _, name in models], fontsize=9)
        n = scores[256]["n_nets"][group]
        ax.set_title(f"{title}, {n:,} nets", fontsize=10)
        ax.set_ylim(0, 0.30)
        clean(ax)
    axes[0].set_ylabel("IoU on copper pixels, both layers", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", title="Raster size", title_fontsize=9)
    fig.suptitle("Copper prediction on boards from repositories never seen in training", fontsize=10.5)
    save(fig, "model_comparison.png")


def model_layers(scores):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    rows = {size: scores[size]["models"]["unet_owner"]["all"] for size in SIZES}
    parts = (("front", "Front layer"), ("back", "Back layer"), ("overall", "Both layers"))
    for k, size in enumerate(SIZES):
        bars = ax.bar([i + (k - 0.5) * 0.38 for i in range(len(parts))], [rows[size][p]["iou"] for p, _ in parts],
                      width=0.36, color=BLUE[size], label=f"{size} px")
        label_bars(ax, bars, pad=0.004)
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([name for _, name in parts], fontsize=9)
    ax.set_ylabel("IoU on copper pixels", fontsize=9)
    ax.set_ylim(0, 0.38)
    ax.set_title("UNet by layer", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left", title="Raster size", title_fontsize=9)
    clean(ax)

    measures = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
    for k, size in enumerate(SIZES):
        bars = bx.bar([i + (k - 0.5) * 0.38 for i in range(len(measures))],
                      [rows[size]["overall"][m] for m, _ in measures], width=0.36, color=BLUE[size])
        label_bars(bx, bars, pad=0.006)
    bx.set_xticks(range(len(measures)))
    bx.set_xticklabels([name for _, name in measures], fontsize=9)
    bx.set_ylim(0, 0.56)
    bx.set_title("UNet precision and recall, both layers", fontsize=10)
    clean(bx)
    fig.suptitle("UNet trained under the repository split, all 168 held out boards", fontsize=10.5)
    save(fig, "model_layers.png")


def model_precision_recall(scores):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, (measure, title) in zip(axes, (("precision", "Precision"), ("recall", "Recall"))):
        for k, size in enumerate(SIZES):
            values = [scores[size]["models"][m]["all"]["overall"][measure] for m, _ in MODELS]
            bars = ax.bar([i + (k - 0.5) * 0.38 for i in range(len(MODELS))], values, width=0.36,
                          color=BLUE[size], label=f"{size} px")
            label_bars(ax, bars, pad=0.006)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([name for _, name in MODELS], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 0.56)
        clean(ax)
    axes[0].set_ylabel("Share of pixels, both layers", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", title="Raster size", title_fontsize=9)
    fig.suptitle("Precision and recall on all 168 held out boards, models trained under the repository split", fontsize=10.5)
    save(fig, "model_precision_recall.png")


def model_context(scores):
    panels = (("test", "96 test boards"), ("all", "All 168 held out boards"))
    rows = (("unet_owner", "as stored", 1.0), ("unet_owner_empty_context", "emptied", 0.45))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, (group, title) in zip(axes, panels):
        for i, size in enumerate(SIZES):
            for k, (model, label, alpha) in enumerate(rows):
                value = scores[size]["models"][model][group]["overall"]["iou"]
                bar = ax.bar(i + (k - 0.5) * 0.38, value, width=0.36, color=BLUE[256], alpha=alpha,
                             label=f"Other nets' copper {label}" if i == 0 else None)
                label_bars(ax, bar, pad=0.004)
            base = scores[size]["models"]["heuristic_owner"][group]["overall"]["iou"]
            ax.plot([i - 0.42, i + 0.42], [base, base], color=COLORS["heuristic"], lw=1.6, ls="--",
                    label="Distance heuristic" if i == 0 else None)
        ax.set_xticks(range(len(SIZES)))
        ax.set_xticklabels([f"UNet, {size} px" for size in SIZES], fontsize=9)
        ax.set_title(f"{title}, {scores[256]['n_nets'][group]:,} nets", fontsize=10)
        ax.set_ylim(0, 0.30)
        clean(ax)
    axes[0].set_ylabel("IoU on copper pixels, both layers", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("The UNet with and without the copper of the other nets in its input, repository split", fontsize=10.5)
    save(fig, "model_context.png")


def lightgbm_features():
    gain = load("baselines_owner_256.json")["lightgbm"]["feature_importance_gain"]
    order = sorted(FEATURES, key=lambda f: gain["front"][f] + gain["back"][f])
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    for k, (layer, color) in enumerate((("back", BLUE[256]), ("front", "#c8641a"))):
        total = sum(gain[layer].values())
        values = [100.0 * gain[layer][f] / total for f in order]
        bars = ax.barh([i + (k - 0.5) * 0.38 for i in range(len(order))], values, height=0.36, color=color,
                       label=f"{layer} layer booster")
        for bar in bars:
            ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.1f}",
                    va="center", ha="left", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([FEATURES[f] for f in order], fontsize=9)
    ax.set_xlabel("Share of the total gain, percent", fontsize=9)
    ax.set_xlim(0, 76)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("What LightGBM splits on, 256 px, repository split", fontsize=10)
    clean(ax)
    save(fig, "lightgbm_features.png")


def route_guide_resolution():
    old, new = load("route_grid_256_summary.json"), load("model_grid_256/route_grid_256_summary.json")

    def arm(summary, halo, name):
        return summary["held_out"][f"halo_{halo}"]["full_board"]["stored"]["all"][name]

    bars = (("none", "no\nguide", old, COLORS["none"]),
            ("heuristic", "heuristic\n128 px", old, LIGHT["heuristic"]), ("heuristic", "heuristic\n256 px", new, COLORS["heuristic"]),
            ("unet", "UNet\n128 px", old, LIGHT["unet"]), ("unet", "UNet\n256 px", new, COLORS["unet"]),
            ("oracle", "oracle", old, COLORS["oracle"]))
    labels, colors = [b[1] for b in bars], [b[3] for b in bars]
    total = arm(old, 0, "none")["nets_attempted"]
    fig, grid = plt.subplots(2, 2, figsize=(11.5, 7.6))
    axes = list(grid.ravel())
    for ax, halo, title in ((axes[0], 0, "Nets completed, no clearance"), (axes[1], 1, "Nets completed, one cell clearance")):
        values = [arm(s, halo, a)["nets_completed"] for a, _, s, _ in bars]
        ax.axhline(values[0], color=COLORS["none"], lw=0.8, ls=":")
        ax.scatter(range(len(bars)), values, c=colors, s=70, zorder=3, edgecolors="#333333", linewidths=0.5)
        for i, v in enumerate(values):
            ax.text(i, v + 6, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(min(values) - 40, max(values) + 40)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(f"{title}\nof {total:,}, axis does not start at zero", fontsize=9.5)
    for ax, key, title, fmt, scale in ((axes[2], "vias", "Vias, no clearance", "{:,.0f}", 1.0),
                                       (axes[3], "overlap_same_layer", "Routed cells on the human copper of the same\nnet and layer, percent, no clearance", "{:.1f}", 100.0)):
        values = [scale * arm(s, 0, a)[key] for a, _, s, _ in bars]
        drawn = ax.bar(range(len(bars)), values, color=colors, width=0.65)
        label_bars(ax, drawn, fmt=fmt, pad=max(values) * 0.01)
        ax.set_ylim(0, max(values) * 1.12)
        ax.set_title(title, fontsize=9.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax in axes:
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels(labels, fontsize=8)
        clean(ax)
    fig.suptitle(f"Guided routing on the 256 px grid, stored net order, all {sum(old['n_boards'].values())} held out boards.\n"
                 "128 px and 256 px name the size the guide is computed at.", fontsize=10.5)
    save(fig, "route_guide_resolution.png")


def main():
    training_curves()
    scores = {size: load(f"held_out_scores_{size}.json") for size in SIZES}
    model_comparison(scores)
    model_layers(scores)
    model_precision_recall(scores)
    model_context(scores)
    lightgbm_features()
    route_guide_resolution()


if __name__ == "__main__":
    main()
