"""
phase1_plots.py — descriptive plots for the n=1000 layer-diagnostics review.
============================================================================
Reads the CSV/JSON outputs of compute_layer_entropy.py and
compute_layer_diagnostics.py for both QLoRA and QDoRA variants. Produces 8
publication-quality plots in {analysis_root}/figs/phase1/ for the layer-
selection review.

PHASE 1 — descriptive only. Does NOT make any layer-selection decision.

Plots produced (all PDF, 300 DPI):
  (a) entropy_curve_qlora.pdf, entropy_curve_qdora.pdf
        Per-variant entropy curve across 24 layers with ±1 std band.
  (a) entropy_overlay.pdf
        Both variants on one set of axes — does the dip appear at the same layer?
  (b) correlation_curve.pdf, jaccard_curve.pdf, peak_to_mean_curve.pdf
        Per-metric overlay across both variants.
  (c) combined_axes.pdf  ← MOST IMPORTANT
        Stacked subplots — entropy on top, pairwise correlation in middle,
        Jaccard at bottom. Same x-axis. Reveals whether entropy minimum aligns
        with correlation minimum at the same layer (= clean grounding signal)
        or not (= methodologically interesting case requiring a careful rule).
  (d) top_patch_concentration.pdf
        Per-layer count of distinct (row, col) positions appearing in any
        content word's top-5, both variants overlaid. Grounding → many;
        register → few.

USAGE
    python phase1_plots.py
    python phase1_plots.py --analysis_root /path/to/analysis
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VARIANTS = ["qlora", "qdora"]
COLORS = {"qlora": "#1f77b4", "qdora": "#2ca02c"}
# Proper-case display names for variants (paper-ready, replaces ad-hoc .upper())
PROPER_NAMES = {"qlora": "QLoRA", "qdora": "QDoRA"}
DPI = 300
FIGWIDTH_SINGLE = 5.5  # single-axis plot
FIGHEIGHT_SINGLE = 3.2


def load_variant_data(analysis_root, variant):
    """Returns (entropy_df, diag_df, top_patches_dict) for the variant."""
    vroot = os.path.join(analysis_root, variant)
    entropy_csv = os.path.join(vroot, "layer_entropy.csv")
    diag_csv = os.path.join(vroot, "layer_diagnostics.csv")
    top_patches_json = os.path.join(vroot, "top_patches_per_layer.json")
    if not os.path.exists(entropy_csv):
        raise FileNotFoundError(f"Missing {entropy_csv} — run compute_layer_entropy.py first")
    if not os.path.exists(diag_csv):
        raise FileNotFoundError(f"Missing {diag_csv} — run compute_layer_diagnostics.py first")
    if not os.path.exists(top_patches_json):
        raise FileNotFoundError(f"Missing {top_patches_json} — run compute_layer_diagnostics.py first")
    return (
        pd.read_csv(entropy_csv),
        pd.read_csv(diag_csv),
        json.load(open(top_patches_json)),
    )


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _save(fig, out_path):
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  → wrote {out_path}")


def _style_axis(ax, xlabel="Decoder layer index", ylabel=None, title=None,
                title_loc="center"):
    ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title, fontsize=10, loc=title_loc)
    ax.grid(True, alpha=0.3)


# ---------------------------------------------------------------------------
# (a) Entropy curves
# ---------------------------------------------------------------------------
def plot_entropy_per_variant(entropy_df, variant, out_path, n_images):
    fig, ax = plt.subplots(figsize=(FIGWIDTH_SINGLE, FIGHEIGHT_SINGLE), dpi=DPI)
    L = entropy_df["layer"].values
    m = entropy_df["mean_entropy"].values
    s = entropy_df["std_entropy"].values
    c = COLORS[variant]
    ax.plot(L, m, color=c, lw=1.6, label=f"{PROPER_NAMES[variant]} mean")
    ax.fill_between(L, m - s, m + s, color=c, alpha=0.2, label="±1 std")
    # Mark argmin (no claim it's "selected" — just visual reference)
    L_star = int(np.argmin(m))
    ax.axvline(L_star, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.scatter([L_star], [m[L_star]], color="C3", s=22, zorder=5,
               label=f"argmin = L{L_star}")
    _style_axis(ax, ylabel="Mean attention entropy (nats)",
                title=f"Attention entropy across decoder layers\n"
                      f"({PROPER_NAMES[variant]}, n={n_images} validation images)")
    ax.legend(fontsize=7, loc="best")
    _save(fig, out_path)


def plot_entropy_overlay(records, out_path):
    fig, ax = plt.subplots(figsize=(FIGWIDTH_SINGLE, FIGHEIGHT_SINGLE), dpi=DPI)
    for v in VARIANTS:
        df = records[v]["entropy"]
        L, m, s = df["layer"].values, df["mean_entropy"].values, df["std_entropy"].values
        c = COLORS[v]
        ax.plot(L, m, color=c, lw=1.6, label=f"{PROPER_NAMES[v]} mean")
        ax.fill_between(L, m - s, m + s, color=c, alpha=0.15)
        L_star = int(np.argmin(m))
        ax.scatter([L_star], [m[L_star]], color=c, s=22, zorder=5,
                   edgecolor="black", linewidth=0.6, label=f"{PROPER_NAMES[v]} argmin = L{L_star}")
    _style_axis(ax, ylabel="Mean attention entropy (nats)",
                title="Attention entropy: QLoRA vs QDoRA across decoder layers")
    ax.legend(fontsize=7, loc="best")
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# (b) Per-metric overlay plots
# ---------------------------------------------------------------------------
def plot_metric_overlay(records, mean_col, std_col, ylabel, title, out_path,
                        argmin_better=True, figsize=None, title_fontsize=None,
                        title_loc="center", use_suptitle=False):
    """Overlay one diagnostic metric across both variants.

    `figsize`, `title_fontsize`, `title_loc`, and `use_suptitle` are optional
    overrides; default behavior matches the original single-axis plot style.

    Setting `use_suptitle=True` renders the title via fig.suptitle() instead
    of ax.set_title(). This is what plot_combined_axes uses and is preferable
    for long multi-line titles — they sit cleanly above the figure rather than
    being attached to the axes (which can look detached for long text).
    """
    fs = figsize if figsize is not None else (FIGWIDTH_SINGLE, FIGHEIGHT_SINGLE)
    fig, ax = plt.subplots(figsize=fs, dpi=DPI)
    for v in VARIANTS:
        df = records[v]["diag"]
        L = df["layer"].values
        m = df[mean_col].values
        s = df[std_col].values
        c = COLORS[v]
        ax.plot(L, m, color=c, lw=1.6, label=f"{PROPER_NAMES[v]} mean")
        ax.fill_between(L, m - s, m + s, color=c, alpha=0.15)
        L_extreme = int(np.argmin(m) if argmin_better else np.argmax(m))
        ax.scatter([L_extreme], [m[L_extreme]], color=c, s=22, zorder=5,
                   edgecolor="black", linewidth=0.6,
                   label=f"{PROPER_NAMES[v]} {'argmin' if argmin_better else 'argmax'} = L{L_extreme}")
    if use_suptitle:
        # Title goes above the figure via fig.text with wrap=True. matplotlib
        # auto-breaks the title at word boundaries based on the actual figure
        # width — no manual \n or textwrap pre-processing needed. We reserve
        # space at the top of the figure (subplots_adjust(top=...)) for the
        # title block, then place the text there.
        _style_axis(ax, ylabel=ylabel, title=None)
        fs_title = title_fontsize if title_fontsize is not None else 10
        ha = "left" if title_loc == "left" else ("right" if title_loc == "right" else "center")
        x = 0.02 if title_loc == "left" else (0.98 if title_loc == "right" else 0.5)
        ax.legend(fontsize=7, loc="best")
        # Reserve top 25% of the figure for the title (works for ~3-4 wrapped lines).
        # IMPORTANT: do NOT call tight_layout() here — it would override the
        # subplots_adjust top= setting and re-fill the reserved space, causing
        # the title to overlap the plot. Save directly with bbox_inches='tight'.
        fig.subplots_adjust(top=0.75)
        fig.text(x, 0.98, title, fontsize=fs_title, ha=ha, va="top", wrap=True)
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  → wrote {out_path}")
    else:
        _style_axis(ax, ylabel=ylabel, title=title, title_loc=title_loc)
        if title_fontsize is not None:
            ax.title.set_fontsize(title_fontsize)
        ax.legend(fontsize=7, loc="best")
        _save(fig, out_path)


# ---------------------------------------------------------------------------
# (c) Combined-axes stacked figure
# ---------------------------------------------------------------------------
def plot_combined_axes(records, out_path):
    # Dynamic layer count from data — works for any model size (24 / 28 / 80 ...)
    n_layers = int(max(records["qlora"]["entropy"]["layer"])) + 1

    fig, axes = plt.subplots(3, 1, figsize=(7, 8), dpi=DPI, sharex=True)
    metrics = [
        ("entropy", "mean_entropy", "std_entropy",
         "Mean attention entropy (nats)", True, "Lower = sharper attention"),
        ("diag",    "pairwise_corr_mean", "pairwise_corr_std",
         "Pairwise word-vector correlation", True, "Lower = words attend differently (grounding)"),
        ("diag",    "topk_jaccard_mean", "topk_jaccard_std",
         "Top-10 patch Jaccard overlap", True, "Lower = different top-K per word (grounding)"),
    ]
    for ax, (table, mcol, scol, ylabel, argmin_better, sub) in zip(axes, metrics):
        for v in VARIANTS:
            df = records[v][table]
            L = df["layer"].values
            m = df[mcol].values
            s = df[scol].values
            c = COLORS[v]
            ax.plot(L, m, color=c, lw=1.6, label=f"{PROPER_NAMES[v]}")
            ax.fill_between(L, m - s, m + s, color=c, alpha=0.15)
            L_extreme = int(np.argmin(m) if argmin_better else np.argmax(m))
            ax.scatter([L_extreme], [m[L_extreme]], color=c, s=22, zorder=5,
                       edgecolor="black", linewidth=0.6)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.3)
        # Medium-dark gray, semibold, no italic — keeps the original gray look
        # but darker so the labels are clearly readable in print.
        ax.text(0.99, 0.95, sub, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color="#555", weight="semibold")
        ax.legend(fontsize=7, loc="best")

    axes[-1].set_xlabel("Decoder layer index")
    # Single continuous title (one block, sentence-separated). The \n at the
    # semicolon is purely a layout break to keep the line widths reasonable —
    # the user wanted no separate "subtitle" treatment.
    fig.suptitle(
        f"Per-layer attention diagnostics across all {n_layers} decoder layers. "
        f"QLoRA and QDoRA variants overlaid;\n"
        f"markers indicate the per-variant layer of minimum value for each metric.",
        fontsize=10, y=0.995,
    )
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# (d) Top-patch concentration
# ---------------------------------------------------------------------------
def plot_top_patch_concentration(records, out_path):
    fig, ax = plt.subplots(figsize=(FIGWIDTH_SINGLE, FIGHEIGHT_SINGLE), dpi=DPI)
    layers = None
    for v in VARIANTS:
        per_layer = records[v]["top_patches"]["per_layer"]
        layers = sorted(int(L) for L in per_layer.keys())
        counts = [per_layer[str(L)]["unique_patches_in_any_top5"] for L in layers]
        c = COLORS[v]
        ax.plot(layers, counts, color=c, lw=1.6, marker="o", ms=3,
                label=f"{PROPER_NAMES[v]}")
        L_min = layers[int(np.argmin(counts))]
        L_max = layers[int(np.argmax(counts))]
        ax.scatter([L_min], [min(counts)], color=c, s=22, zorder=5,
                   edgecolor="black", linewidth=0.6,
                   label=f"{PROPER_NAMES[v]} fewest = L{L_min} ({min(counts)} patches)")
    ax.axhline(729, color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.text(0.5, 729, " all 729 patches (max possible)", color="gray", fontsize=7,
            va="bottom", ha="left")
    _style_axis(ax, ylabel="Unique patches appearing in any content-word top-5",
                title="Top-5 patch diversity across decoder layers\n"
                      "(many = grounding diversity; few = register concentration)")
    ax.legend(fontsize=7, loc="best")
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"],
                   help="Used to namespace default analysis_root.")
    p.add_argument("--analysis_root", default=None,
                   help="Default: results/explainability/{model_size}/analysis")
    args = p.parse_args()
    if args.analysis_root is None:
        args.analysis_root = (
            f"/projects/bfxe/mhoque/imageclefmed2026/results/explainability/"
            f"{args.model_size}/analysis"
        )

    records = {}
    for v in VARIANTS:
        e_df, d_df, top_p = load_variant_data(args.analysis_root, v)
        records[v] = {"entropy": e_df, "diag": d_df, "top_patches": top_p,
                      "n_images": int(top_p.get("n_validation_samples", -1))}

    # Dynamic layer count from data — drives publication-grade titles below.
    n_layers = int(max(records["qlora"]["entropy"]["layer"])) + 1

    out_dir = os.path.join(args.analysis_root, "figs", "phase1")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output dir: {out_dir}")
    print(f"Detected {n_layers} decoder layers (used in titles)")

    # (a) per-variant entropy + overlay
    for v in VARIANTS:
        plot_entropy_per_variant(
            records[v]["entropy"], v,
            os.path.join(out_dir, f"entropy_curve_{v}.pdf"),
            n_images=records[v]["n_images"],
        )
    plot_entropy_overlay(records, os.path.join(out_dir, "entropy_overlay.pdf"))

    # (b) per-metric overlays
    plot_metric_overlay(
        records, "pairwise_corr_mean", "pairwise_corr_std",
        ylabel="Pairwise word-vector correlation",
        title="Per-layer pairwise correlation (low = words attend differently → grounding)",
        out_path=os.path.join(out_dir, "correlation_curve.pdf"),
        argmin_better=True,
    )
    plot_metric_overlay(
        records, "topk_jaccard_mean", "topk_jaccard_std",
        ylabel="Top-10 patch Jaccard overlap",
        title="Per-layer top-10 Jaccard (low = different top-K per word → grounding)",
        out_path=os.path.join(out_dir, "jaccard_curve.pdf"),
        argmin_better=True,
    )
    # Title is one continuous string — matplotlib's wrap=True (set inside
    # plot_metric_overlay when use_suptitle=True) auto-breaks at word boundaries
    # based on the actual figure width. No manual \n, no character-count math.
    plot_metric_overlay(
        records, "peak_to_mean_mean", "peak_to_mean_std",
        ylabel="Peak-to-mean attention ratio",
        title=(
            f"Per-layer peak-to-mean attention ratio across {n_layers} decoder layers. "
            "High ratio indicates concentrated attention peaks; combined with pairwise "
            "word-vector correlation, this distinguishes grounding (sharp peaks at varying "
            "positions per word) from register (sharp peaks at fixed positions across all words)."
        ),
        out_path=os.path.join(out_dir, "peak_to_mean_curve.pdf"),
        argmin_better=False,  # high p2m is sharper; mark the max
        figsize=(7.5, 4.0),
        title_fontsize=8.5,
        title_loc="left",
        use_suptitle=True,
    )

    # (c) combined-axes stacked figure
    plot_combined_axes(records, os.path.join(out_dir, "combined_axes.pdf"))

    # (d) top-5 patch concentration
    plot_top_patch_concentration(records, os.path.join(out_dir, "top_patch_concentration.pdf"))

    print(f"\nDone. {len(os.listdir(out_dir))} files in {out_dir}")
    print("These are descriptive plots only — no layer selection has been made.")


if __name__ == "__main__":
    main()
