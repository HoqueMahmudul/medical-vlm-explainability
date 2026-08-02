"""
compute_layer_entropy.py — Step 2 of the ImageCLEF explainability pipeline.
==========================================================================
Empirically identifies the visual-grounding layer band per variant by
computing mean Shannon entropy of attention over the 729 base-crop tokens,
across all decoder layers, averaged over content-word caption tokens
across all validation-set NPZs from Step 1.

Per-variant outputs (under <variant_root>/):
    layer_entropy.csv             columns: layer, mean_entropy, std_entropy
    selected_layers.json          variant, strategy, layers, rationale
    figs/layer_diagnostic.pdf     publication-quality diagnostic (300 DPI)

Optional combined-overlay figure (when both variants run): figs/layer_diagnostic_combined.pdf

USAGE
    python compute_layer_entropy.py --variant qlora
    python compute_layer_entropy.py --variant qdora
    python compute_layer_entropy.py --variant qlora --combine_with qdora
        # additionally produces the combined overlay using both variants' CSVs

TOKEN INCLUSION RULE (locked in 2026-04-25 per hand-off)
    A sub-token is included in the entropy average iff:
      (1) its parent word appears in the per-image `caption_words_json` (i.e., it
          IS a generated-caption token, not padding/EOS/template marker), AND
      (2) the parent word is NOT in the function-word stoplist below.

    Punctuation, EOS (<|im_end|>), pad, and chat-template close markers are
    excluded by virtue of (1) — they are never tracked in caption_words.
    Stoplist excludes function words like "a", "the", "is", "showing", "image".

    The pooled set of (image, sub-token) pairs is what the per-layer entropy
    is averaged over. Per-image stats are then aggregated to per-layer
    mean ± std across the validation set.

CURVE-STRUCTURE SANITY CHECK (locked in 2026-04-25 per hand-off)
    Before locking selected_layers.json from the entropy minimum:
      A. Compute range = max(per_layer_means) - min(per_layer_means).
         If range < 0.05 × overall_mean, the curve is flat → INCONCLUSIVE.
      B. Compute std of per_layer_means. If max(|mean_layer - overall_mean|)
         <= std, no layer separates from the global mean → INCONCLUSIVE.

    If either A or B trips, fall back to the literature middle band [10–15]
    and record `strategy: "fallback_middle_band"` with `inconclusive: true`
    in selected_layers.json. Honest reporting; the methods write-up will
    state "entropy criterion was uninformative for this n=10 validation set;
    literature middle band used as fallback" if this happens.

    Otherwise, use the entropy_min_band rule:
      L* = argmin(per_layer_means)
      band = [L for L in layers if mean[L] <= mean[L*] × 1.05]
      Use the contiguous run containing L* if multiple disjoint groups exist.
"""

import argparse
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Function-word stoplist (matches PDF Task 2.1 exactly + visualize_one.py STOPLIST)
STOPLIST = {
    "a", "an", "the", "of", "in", "on", "with", "and", "or", "is", "are",
    "was", "were", "to", "for", "this", "that", "shows", "showing", "image",
    ",", ".", ":", ";",
}

ENTROPY_TOLERANCE = 1.05  # band = layers within entropy_min × 1.05
INCONCLUSIVE_RANGE_FRAC = 0.05  # if (max-min)/mean < this, curve is flat
FALLBACK_MIDDLE_BAND = list(range(10, 16))  # [10, 11, 12, 13, 14, 15]


def load_validation_npzs(captures_variant_root, split="validation"):
    """Enumerate all sample_*/attention.npz under {captures_variant_root}/{split}/.

    Uses directory enumeration rather than the manifest CSV, robust to any
    manifest stale-row issues (which the dedupe-on-open patch already fixes,
    but defensive-coding here too).

    Sorting note: glob returns sample_0, sample_1, sample_10, sample_100, ...
    (lexicographic). For analysis this is fine — order doesn't affect aggregates.
    If a Python `sorted` natural-sort is needed downstream, do it then.
    """
    pattern = os.path.join(captures_variant_root, split, "sample_*", "attention.npz")
    paths = sorted(glob.glob(pattern))
    return paths


def shannon_entropy(p, eps=1e-10):
    """H = -Σ p log(p+eps), natural log. Input p is a 1-D probability vector."""
    return float(-(p * np.log(p + eps)).sum())


def compute_per_image_entropy(npz_path):
    """For one NPZ, compute per-layer mean entropy averaged over content tokens.

    Returns: dict with
        per_layer_entropy:  np.ndarray (num_layers,) — mean over content tokens
        n_content_tokens:   int — number of sub-tokens included
        image_id:           str
    """
    npz = np.load(npz_path, allow_pickle=False)
    attn = npz["attention"]  # (num_layers, num_heads, num_gen, 729) fp16
    caption_words = json.loads(str(npz["caption_words_json"]))
    image_id = str(npz["image_id"])

    # Token inclusion rule: (1) sub-token belongs to a word in caption_words AND
    # (2) that word is not in STOPLIST.
    content_token_indices = []
    for word_struct in caption_words:
        if word_struct["word"].lower().strip() in STOPLIST:
            continue
        content_token_indices.extend(word_struct["token_indices"])

    if not content_token_indices:
        return None  # no content tokens — skip this image's contribution

    num_layers = attn.shape[0]
    per_layer_entropy = np.zeros(num_layers, dtype=np.float64)

    for L in range(num_layers):
        layer_attn = attn[L].astype(np.float32)             # (num_heads, num_gen, 729)
        head_avg = layer_attn.mean(axis=0)                  # (num_gen, 729)
        # Re-normalize each row to sum to 1 (slice broke the original normalization)
        row_sums = head_avg.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        normed = head_avg / row_sums                        # (num_gen, 729)

        token_entropies = []
        for t in content_token_indices:
            token_entropies.append(shannon_entropy(normed[t]))
        per_layer_entropy[L] = np.mean(token_entropies)

    return {
        "per_layer_entropy": per_layer_entropy,
        "n_content_tokens": len(content_token_indices),
        "image_id": image_id,
    }


def aggregate_across_images(per_image_records):
    """Stack (num_images, num_layers) and return mean and std per layer."""
    stack = np.stack([r["per_layer_entropy"] for r in per_image_records])  # (n_imgs, n_layers)
    return stack.mean(axis=0), stack.std(axis=0)


def select_layer_band(mean_entropy):
    """Apply curve-structure sanity check + entropy_min_band selection.

    Returns: (layers, strategy, inconclusive, rationale)
    """
    mean = float(mean_entropy.mean())
    rng = float(mean_entropy.max() - mean_entropy.min())
    std_layers = float(mean_entropy.std())
    deviations = np.abs(mean_entropy - mean)

    # Sanity A: flat curve
    flat_curve = rng < INCONCLUSIVE_RANGE_FRAC * mean
    # Sanity B: no layer separates from overall mean
    no_separation = deviations.max() <= std_layers

    if flat_curve or no_separation:
        rationale = (
            f"INCONCLUSIVE entropy curve "
            f"(range={rng:.4f}, overall_mean={mean:.4f}, std={std_layers:.4f}, "
            f"max_dev={deviations.max():.4f}). "
            f"Flat curve criterion (range/mean < {INCONCLUSIVE_RANGE_FRAC}): "
            f"{'TRIPPED' if flat_curve else 'ok'}. "
            f"No-separation criterion (max_dev <= std): "
            f"{'TRIPPED' if no_separation else 'ok'}. "
            f"Falling back to literature middle band {FALLBACK_MIDDLE_BAND}."
        )
        return FALLBACK_MIDDLE_BAND, "fallback_middle_band", True, rationale

    # entropy_min_band: argmin + tolerance
    L_star = int(np.argmin(mean_entropy))
    threshold = mean_entropy[L_star] * ENTROPY_TOLERANCE
    candidates = [int(L) for L in range(len(mean_entropy)) if mean_entropy[L] <= threshold]

    # Take the contiguous run containing L*
    L_star_idx = candidates.index(L_star)
    band = [L_star]
    # extend right
    for i in range(L_star_idx + 1, len(candidates)):
        if candidates[i] == band[-1] + 1:
            band.append(candidates[i])
        else:
            break
    # extend left
    for i in range(L_star_idx - 1, -1, -1):
        if candidates[i] == band[0] - 1:
            band.insert(0, candidates[i])
        else:
            break

    rationale = (
        f"entropy_min at L*={L_star} (mean={mean_entropy[L_star]:.4f}); "
        f"contiguous band within {ENTROPY_TOLERANCE}x tolerance "
        f"(threshold={threshold:.4f}); "
        f"selected layers={band}. "
        f"Curve range={rng:.4f}, overall_mean={mean:.4f}, std={std_layers:.4f} (informative)."
    )
    return band, "entropy_min_band", False, rationale


def plot_layer_diagnostic(mean_entropy, std_entropy, selected_layers, variant,
                          out_path, n_images, inconclusive=False):
    """Single-variant diagnostic plot at 300 DPI, ~5x3 inches."""
    fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
    layers = np.arange(len(mean_entropy))
    ax.plot(layers, mean_entropy, color="C0", lw=1.6, label="Mean entropy")
    ax.fill_between(layers, mean_entropy - std_entropy, mean_entropy + std_entropy,
                    color="C0", alpha=0.2, label="±1 std")
    # Highlight selected band
    for L in selected_layers:
        ax.axvspan(L - 0.5, L + 0.5, color="C1", alpha=0.18)
    ax.scatter(selected_layers, mean_entropy[selected_layers],
               color="C1", s=22, zorder=5, label=f"Selected (n={len(selected_layers)})")
    if inconclusive:
        ax.text(0.02, 0.95, "INCONCLUSIVE — fallback band used",
                transform=ax.transAxes, fontsize=8, color="firebrick",
                va="top", style="italic")

    ax.set_xlabel("Decoder layer index")
    ax.set_ylabel("Mean attention entropy (nats)")
    title_variant = variant.upper()
    ax.set_title(f"Attention entropy across decoder layers\n"
                 f"(LLaVA-OneVision-0.5B + {title_variant}, validation n={n_images})",
                 fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_combined_overlay(records_by_variant, out_path, n_images_per_variant):
    """Both variants on the same axes for the variant-comparison figure."""
    fig, ax = plt.subplots(figsize=(5.5, 3), dpi=300)
    colors = {"qlora": "C0", "qdora": "C2"}
    for v, rec in records_by_variant.items():
        layers = np.arange(len(rec["mean"]))
        c = colors.get(v, "C3")
        ax.plot(layers, rec["mean"], color=c, lw=1.6, label=f"{v.upper()} mean")
        ax.fill_between(layers, rec["mean"] - rec["std"], rec["mean"] + rec["std"],
                        color=c, alpha=0.15)
        for L in rec["selected"]:
            ax.scatter(L, rec["mean"][L], color=c, s=22, zorder=5)
    ax.set_xlabel("Decoder layer index")
    ax.set_ylabel("Mean attention entropy (nats)")
    ax.set_title(f"Attention entropy: QLoRA vs QDoRA\n"
                 f"(LLaVA-OneVision-0.5B, validation n={n_images_per_variant} per variant)",
                 fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_variant(variant, captures_root, analysis_root, split="validation"):
    captures_variant_root = os.path.join(captures_root, variant)
    analysis_variant_root = os.path.join(analysis_root, variant)
    os.makedirs(analysis_variant_root, exist_ok=True)

    if not os.path.isdir(captures_variant_root):
        raise FileNotFoundError(f"Captures root not found: {captures_variant_root}")

    npz_paths = load_validation_npzs(captures_variant_root, split=split)
    if not npz_paths:
        raise FileNotFoundError(f"No NPZs found at {captures_variant_root}/{split}/sample_*/attention.npz")

    print(f"\n=== {variant.upper()}: {len(npz_paths)} {split} NPZs ===")

    per_image_records = []
    verbose = len(npz_paths) <= 20  # avoid spamming for n=1000 runs
    for i, p in enumerate(npz_paths):
        rec = compute_per_image_entropy(p)
        if rec is None:
            if verbose:
                print(f"  SKIP {os.path.basename(os.path.dirname(p))}: no content tokens")
            continue
        per_image_records.append(rec)
        if verbose:
            print(f"  {rec['image_id']}: {rec['n_content_tokens']} content tokens, "
                  f"per-layer entropy range "
                  f"[{rec['per_layer_entropy'].min():.3f}, {rec['per_layer_entropy'].max():.3f}]")
        elif (i + 1) % 100 == 0:
            print(f"  processed {i+1}/{len(npz_paths)}")

    if not per_image_records:
        raise RuntimeError("No usable images (all had only function-word captions?)")

    mean_entropy, std_entropy = aggregate_across_images(per_image_records)

    # PHASE 1: Save CSV only. NO selection JSON, NO figure.
    # Selection is deferred to a manual review step (Phase 1.5) per the
    # n=1000 protocol — write only the raw aggregate so the layer-selection
    # rule can be decided based on the actual data shape at scale.
    csv_path = os.path.join(analysis_variant_root, "layer_entropy.csv")
    pd.DataFrame({
        "layer": np.arange(len(mean_entropy)),
        "mean_entropy": mean_entropy,
        "std_entropy": std_entropy,
    }).to_csv(csv_path, index=False)
    print(f"  → wrote {csv_path}")
    print(f"  Mean entropy range across layers: "
          f"[{mean_entropy.min():.3f}, {mean_entropy.max():.3f}], "
          f"argmin at L={int(np.argmin(mean_entropy))}, "
          f"argmax at L={int(np.argmax(mean_entropy))}")

    return {
        "mean": mean_entropy,
        "std": std_entropy,
        "n_images": len(per_image_records),
    }


def run_combined_figure(records_by_variant, output_root):
    """Combined overlay figure under {output_root}/figs/."""
    figs_dir = os.path.join(output_root, "figs")
    os.makedirs(figs_dir, exist_ok=True)
    out_path = os.path.join(figs_dir, "layer_diagnostic_combined.pdf")
    n = min(rec["n_images"] for rec in records_by_variant.values())
    plot_combined_overlay(records_by_variant, out_path, n_images_per_variant=n)
    print(f"\n→ wrote combined overlay: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["qlora", "qdora", "lora", "dora"])
    p.add_argument("--also", default=None, choices=["qlora", "qdora", "lora", "dora"],
                   help="Optional second variant — runs entropy on both. "
                        "(Phase 1: no overlay figure produced; rendering is Phase 2.)")
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"],
                   help="Used to namespace default captures_root/analysis_root.")
    p.add_argument("--captures_root", default=None,
                   help="Default: results/explainability/{model_size}/captures")
    p.add_argument("--analysis_root", default=None,
                   help="Default: results/explainability/{model_size}/analysis")
    p.add_argument("--split", default="validation",
                   help="Split subdir under {captures_root}/{variant}/ (default: validation).")
    args = p.parse_args()
    base = "/projects/bfxe/mhoque/imageclefmed2026/results/explainability"
    if args.captures_root is None:
        args.captures_root = f"{base}/{args.model_size}/captures"
    if args.analysis_root is None:
        args.analysis_root = f"{base}/{args.model_size}/analysis"

    run_variant(args.variant, args.captures_root, args.analysis_root, split=args.split)
    if args.also and args.also != args.variant:
        run_variant(args.also, args.captures_root, args.analysis_root, split=args.split)


if __name__ == "__main__":
    main()
