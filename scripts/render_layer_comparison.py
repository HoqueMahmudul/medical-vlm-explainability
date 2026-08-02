"""
render_layer_comparison.py — Phase 1.5 visual review renders.
==============================================================
Renders 7 layer configurations × 10 random validation samples × 2 variants
(140 per-config PNGs + 20 combined-overview PNGs + 20 metadata.json files)
into rendering/layer_comparison/ for the production layer-selection review.

The seven layer configurations cover the full hypothesis space surfaced
by the n=983 diagnostics:
  - L5            entropy minimum + sharp peaks at varying positions
  - L9            lowest pairwise correlation + lowest Jaccard
  - {5, 9} avg    candidate combined grounding band
  - L10           highest correlation + highest Jaccard (diffuse register)
  - L16           secondary entropy dip (mixed signal)
  - L23           sharp register (high corr + high peak-to-mean)
  - {20-23} avg   literature prior

Sample selection: 10 random samples drawn with seed=20260426 from the
on-disk n=983 captures (intersection of QLoRA and QDoRA available
sample IDs to keep both variants comparable).

Per-config render layout matches captures/{variant}/legacy_n10/sample_0/
visualize_one.png:
  - Original image
  - Summary heatmap (max-aggregated across content words)
  - Summary heatmap with bounding box overlay
  - Per-content-word heatmap panels (top-N by appearance order)
  - Caption text strip below

Bounding boxes use the σ=8 px Gaussian-smoothed Otsu derivation
(heatmap_to_bbox in attention_explainability.py).

USAGE
    python render_layer_comparison.py
    python render_layer_comparison.py --n_samples 10 --seed 20260426

OUTPUT
    rendering/layer_comparison/
    ├── qlora/
    │   ├── sample_<image_id>/
    │   │   ├── L5.png
    │   │   ├── L9.png
    │   │   ├── L5_9_avg.png
    │   │   ├── L10.png
    │   │   ├── L16.png
    │   │   ├── L23.png
    │   │   ├── L20-23_avg.png
    │   │   ├── overview.png
    │   │   └── metadata.json
    │   └── ... (10 samples)
    └── qdora/   (mirror with same sample IDs)
"""

import argparse
import glob
import json
import os
import random
import sys
import traceback

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Reuse the corrected (σ=8 smoothed) heatmap_to_bbox + the upsample helper
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_explainability import attention_to_heatmap, heatmap_to_bbox

# Same stoplist as compute_layer_diagnostics.py and visualize_one.py
STOPLIST = {
    "a", "an", "the", "of", "in", "on", "with", "and", "or", "is", "are",
    "was", "were", "to", "for", "this", "that", "shows", "showing", "image",
    ",", ".", ":", ";",
}

# Layer configurations per model size — derived from each model's own
# Phase 1 diagnostics (selection/identified_layers.json), NOT scaled from 0.5B.
# 0.5B (24 layers): grounding at L5/L9, sharp register at L23, diffuse register at L10.
# 7B   (28 layers): early register at L2 (qualitatively different from 0.5B),
#                   grounding cluster at L14-L16, no terminal sharp register.
# Both sets aim to span the candidate hypothesis space for visual review.
LAYER_CONFIGS_BY_SIZE = {
    "0.5b": [
        ("L5",         [5]),
        ("L9",         [9]),
        ("L5_9_avg",   [5, 9]),
        ("L10",        [10]),
        ("L16",        [16]),
        ("L23",        [23]),
        ("L20-23_avg", [20, 21, 22, 23]),
    ],
    "7b": [
        ("L2",            [2]),                      # early register (highest corr+jaccard)
        ("L8",            [8]),                      # early grounding (high p2m, low corr)
        ("L14",           [14]),                     # lowest entropy + grounding
        ("L15",           [15]),                     # strongest grounding signature
        ("L16",           [16]),                     # grounding (low entropy)
        ("L14_15_16_avg", [14, 15, 16]),             # grounding cluster
        ("L22",           [22]),                     # late-grounding alternative
        ("L24-27_avg",    [24, 25, 26, 27]),         # terminal cluster (paper comparison)
    ],
    # 72b: TBD after 72B Phase 1 analysis completes
}


# ---------------------------------------------------------------------------
# Heatmap construction (mirrors visualize_one.py:generate_word_heatmaps but
# locally to avoid coupling — reused identically)
# ---------------------------------------------------------------------------
def per_word_heatmaps_at_layers(npz, layers, target_size_wh):
    """{word: heatmap (H, W) float32 in [0,1]} for content words only."""
    attn = npz["attention"].astype(np.float32)  # (24, 14, num_gen, 729)
    caption_words = json.loads(str(npz["caption_words_json"]))
    out = {}
    for w in caption_words:
        if w["word"].lower().strip() in STOPLIST:
            continue
        token_indices = w["token_indices"]
        sliced = attn[layers][:, :, token_indices, :]   # (n_layers, 14, n_subtok, 729)
        attn_vec = sliced.mean(axis=(0, 1, 2))          # (729,)
        s = float(attn_vec.sum())
        if s > 0:
            attn_vec = attn_vec / s
        out[w["word"]] = attention_to_heatmap(attn_vec, target_size_wh)
    return out


def overlay_heatmap(image_arr, heatmap, alpha=0.5, cmap="viridis"):
    """Render colormap heatmap on grayscale image at alpha. Returns RGB uint8."""
    gray = cv2.cvtColor(image_arr, cv2.COLOR_RGB2GRAY)
    gray3 = np.stack([gray, gray, gray], axis=-1)
    cmap_fn = plt.colormaps.get_cmap(cmap)
    colored = (cmap_fn(np.clip(heatmap, 0, 1))[..., :3] * 255).astype(np.uint8)
    blended = (gray3.astype(np.float32) * (1 - alpha) +
               colored.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_bbox(image_arr, bbox, color=(255, 0, 0), thickness=3):
    canvas = image_arr.copy()
    if bbox is None:
        return canvas
    x_min, y_min, x_max, y_max = bbox
    cv2.rectangle(canvas, (x_min, y_min), (x_max, y_max), color, thickness)
    return canvas


# ---------------------------------------------------------------------------
# Per-config full render (matches legacy_n10 visualize_one.png layout)
# ---------------------------------------------------------------------------
def render_one_config(npz, image_arr, image_size_wh, config_name, layers,
                      out_path, max_per_word_panels=4):
    """One PNG matching the visualize_one.png layout, but for a specific
    layer configuration. Returns the bbox tuple (or None) for metadata."""
    word_heatmaps = per_word_heatmaps_at_layers(npz, layers, image_size_wh)
    caption_text = str(npz["caption_text"])
    ground_truth = str(npz["ground_truth"])
    image_id = str(npz["image_id"])

    if not word_heatmaps:
        # Render a degenerate panel rather than crashing
        word_heatmaps = {"<no-content-word>": np.zeros((image_arr.shape[0],
                                                        image_arr.shape[1]),
                                                       dtype=np.float32)}

    h_stack = np.stack(list(word_heatmaps.values()))
    summary_heatmap = h_stack.max(axis=0)
    summary_bbox = heatmap_to_bbox(summary_heatmap)  # σ=8 smoothing inside

    word_items = list(word_heatmaps.items())[:max_per_word_panels]
    n_per_word = len(word_items)
    n_cols = max(3 + n_per_word, 4)

    fig = plt.figure(figsize=(n_cols * 4, 6))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[5, 1])

    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(image_arr)
    ax_orig.set_title("Original")
    ax_orig.axis("off")

    ax_heat = fig.add_subplot(gs[0, 1])
    ax_heat.imshow(overlay_heatmap(image_arr, summary_heatmap))
    ax_heat.set_title(f"Summary heatmap [{config_name}]")
    ax_heat.axis("off")

    ax_bbox = fig.add_subplot(gs[0, 2])
    ax_bbox.imshow(draw_bbox(image_arr, summary_bbox))
    ax_bbox.set_title(f"Bounding box: {summary_bbox}")
    ax_bbox.axis("off")

    for i, (word, hm) in enumerate(word_items):
        ax = fig.add_subplot(gs[0, 3 + i])
        ax.imshow(overlay_heatmap(image_arr, hm))
        ax.set_title(f"'{word}'")
        ax.axis("off")

    ax_text = fig.add_subplot(gs[1, :])
    ax_text.axis("off")
    ax_text.text(
        0.01, 0.95,
        "\n".join([
            f"image_id: {image_id}",
            f"GT:  {ground_truth}" if ground_truth else "GT:  (none)",
            f"GEN: {caption_text}",
            f"layer config: {config_name}  (decoder layers used: {layers})",
            f"bbox derivation: σ=8 px Gaussian smoothing → Otsu → connected components → most-attended-component",
        ]),
        family="monospace", fontsize=9, va="top", ha="left",
        transform=ax_text.transAxes,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return summary_bbox


# ---------------------------------------------------------------------------
# Combined overview: 8-panel figure (original + 7 configs as summary heatmap+bbox)
# ---------------------------------------------------------------------------
def render_overview(npz, image_arr, image_size_wh, configs, out_path,
                    image_id, caption_text, ground_truth):
    """Image-wide overview: original image + one panel per layer configuration,
    arranged in a square-ish grid (e.g., 3x3 for 9 panels = 1 original + 8 configs).
    Captions below the grid show full-form metadata.
    """
    import math

    n_panels = len(configs) + 1  # +1 for original
    cols = math.ceil(math.sqrt(n_panels))
    rows = math.ceil(n_panels / cols)

    fig = plt.figure(figsize=(cols * 5.5, rows * 5.5 + 2.0))
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[*([5] * rows), 1.5])

    # Panel 1: original image (top-left)
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(image_arr)
    ax_orig.set_title("Original Image", fontsize=13, fontweight="bold")
    ax_orig.axis("off")

    # Build a list of human-readable descriptions for each panel for the legend below
    panel_descriptions = ["Panel 1: Original Image"]

    for idx, (config_name, layers) in enumerate(configs):
        slot = idx + 1  # slot 0 is original, configs start at slot 1
        r, c = slot // cols, slot % cols
        ax = fig.add_subplot(gs[r, c])

        word_heatmaps = per_word_heatmaps_at_layers(npz, layers, image_size_wh)
        if not word_heatmaps:
            word_heatmaps = {"<no-content-word>":
                             np.zeros((image_arr.shape[0], image_arr.shape[1]),
                                      dtype=np.float32)}
        summary = np.stack(list(word_heatmaps.values())).max(axis=0)
        bbox = heatmap_to_bbox(summary)

        canvas = overlay_heatmap(image_arr, summary)
        canvas = draw_bbox(canvas, bbox, color=(255, 0, 0), thickness=4)
        ax.imshow(canvas)
        layers_str = ", ".join(str(L) for L in layers)
        ax.set_title(
            f"Panel {slot + 1}: {config_name} (Decoder Layer{'s' if len(layers) > 1 else ''} {layers_str})",
            fontsize=11, fontweight="bold",
        )
        ax.axis("off")
        panel_descriptions.append(
            f"Panel {slot + 1}: {config_name} — Decoder Layer{'s' if len(layers) > 1 else ''} {layers_str}, "
            f"Bounding Box (xyxy) = {list(bbox) if bbox is not None else 'None'}"
        )

    # Hide any unused subplot slots (e.g., 3x3 grid with 9 panels has 0 unused; 4x2 with 7 panels has 1 unused)
    used_slots = n_panels
    for s in range(used_slots, rows * cols):
        r, c = s // cols, s % cols
        ax_blank = fig.add_subplot(gs[r, c])
        ax_blank.axis("off")

    # Caption strip below grid: full-form metadata, no abbreviations
    ax_text = fig.add_subplot(gs[-1, :])
    ax_text.axis("off")
    gt_text = ground_truth if ground_truth else "(none)"
    text_lines = [
        f"Image ID:           {image_id}",
        f"Ground Truth:       {gt_text}",
        f"Predicted Caption:  {caption_text}",
        "",
        "Panel Legend (each non-original panel shows: summary heatmap overlaid on the image with red bounding box derived from the heatmap):",
    ] + ["  " + d for d in panel_descriptions]
    ax_text.text(
        0.01, 0.97,
        "\n".join(text_lines),
        family="monospace", fontsize=9.5, va="top", ha="left",
        transform=ax_text.transAxes, wrap=True,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sample selection
# ---------------------------------------------------------------------------
def select_samples(captures_root, variants, seed, n_samples):
    """Draw n_samples sample-IDs that exist in BOTH variants. Logs any swaps."""
    available = {}
    for v in variants:
        pattern = os.path.join(captures_root, v, "validation", "sample_*", "attention.npz")
        # sample dir names are "sample_<i>" where i is the slot index
        sample_ids = []
        for p in glob.glob(pattern):
            sid = os.path.basename(os.path.dirname(p))
            sample_ids.append(sid)
        available[v] = set(sample_ids)
        print(f"  {v}: {len(sample_ids)} samples on disk")

    intersection = sorted(available[variants[0]] & available[variants[1]])
    print(f"  Intersection (in BOTH variants): {len(intersection)} samples")
    only_qlora = available[variants[0]] - available[variants[1]]
    only_qdora = available[variants[1]] - available[variants[0]]
    if only_qlora or only_qdora:
        print(f"  WARNING: {len(only_qlora)} samples only in {variants[0]}, "
              f"{len(only_qdora)} only in {variants[1]} — these are excluded from intersection")

    rng = random.Random(seed)
    chosen = rng.sample(intersection, n_samples)
    print(f"  Selected {n_samples} samples (seed={seed}):")
    for s in chosen:
        print(f"    {s}")
    return chosen, list(only_qlora), list(only_qdora)


# ---------------------------------------------------------------------------
# Per-sample driver
# ---------------------------------------------------------------------------
def render_one_sample(captures_root, render_root, variant, sample_dir_name):
    npz_path = os.path.join(captures_root, variant, "validation",
                            sample_dir_name, "attention.npz")
    npz = np.load(npz_path, allow_pickle=False)

    image_path = str(npz["image_path"])
    image_id = str(npz["image_id"])
    image_pil = Image.open(image_path).convert("RGB")
    image_arr = np.array(image_pil)
    image_size_wh = (image_pil.size[0], image_pil.size[1])  # (W, H)
    caption_text = str(npz["caption_text"])
    ground_truth = str(npz["ground_truth"])

    out_dir = os.path.join(render_root, variant, f"sample_{image_id}")
    os.makedirs(out_dir, exist_ok=True)

    metadata = {
        "image_id": image_id,
        "image_path": image_path,
        "image_size_HW": [image_arr.shape[0], image_arr.shape[1]],
        "ground_truth_caption": ground_truth,
        "generated_caption": caption_text,
        "variant": variant,
        "sample_slot": sample_dir_name,
        "rendering_params": {
            "bbox_smoothing_sigma": 8.0,
            "bbox_min_area_frac": 0.01,
            "max_per_word_panels": 4,
            "stoplist_size": len(STOPLIST),
            "colormap": "viridis",
            "alpha_overlay": 0.5,
        },
        "per_config_bboxes": {},
    }

    # Per-config full renders
    for config_name, layers in LAYER_CONFIGS:
        out_path = os.path.join(out_dir, f"{config_name}.png")
        bbox = render_one_config(
            npz, image_arr, image_size_wh, config_name, layers, out_path,
        )
        metadata["per_config_bboxes"][config_name] = {
            "layers": layers,
            "bbox_xyxy": list(bbox) if bbox is not None else None,
        }

    # Combined overview
    overview_path = os.path.join(out_dir, "overview.png")
    render_overview(npz, image_arr, image_size_wh, LAYER_CONFIGS, overview_path,
                    image_id, caption_text, ground_truth)

    # Metadata JSON
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return out_dir


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"],
                   help="Used to namespace default captures_root/render_root.")
    p.add_argument("--captures_root", default=None,
                   help="Default: results/explainability/{model_size}/captures")
    p.add_argument("--render_root", default=None,
                   help="Default: results/explainability/{model_size}/rendering/layer_comparison")
    p.add_argument("--seed", type=int, default=20260426)
    p.add_argument("--n_samples", type=int, default=10)
    p.add_argument("--variants", nargs="+", default=["qlora", "qdora"])
    p.add_argument("--explicit_sample_dirs", nargs="+", default=None,
                   help="Override random selection. Pass exact sample_dir names "
                        "(e.g., sample_400 sample_239 ...). Useful for cross-model "
                        "comparison so 0.5b and 7b render the SAME images.")
    args = p.parse_args()
    base = "/projects/bfxe/mhoque/imageclefmed2026/results/explainability"
    if args.captures_root is None:
        args.captures_root = f"{base}/{args.model_size}/captures"
    if args.render_root is None:
        args.render_root = f"{base}/{args.model_size}/rendering/layer_comparison"

    # Resolve per-model-size layer configurations and bind to module-level
    # so render_one_sample() / render_overview() can use it unchanged.
    global LAYER_CONFIGS
    if args.model_size not in LAYER_CONFIGS_BY_SIZE:
        raise ValueError(
            f"No LAYER_CONFIGS defined for model_size={args.model_size}. "
            f"Add an entry to LAYER_CONFIGS_BY_SIZE based on this model's own "
            f"selection/identified_layers.json findings."
        )
    LAYER_CONFIGS = LAYER_CONFIGS_BY_SIZE[args.model_size]

    print(f"=== render_layer_comparison.py ===")
    print(f"Model size: {args.model_size}")
    print(f"Layer configs: {[c[0] for c in LAYER_CONFIGS]}")
    print(f"Seed: {args.seed}")
    print(f"Samples: {args.n_samples}")
    print(f"Variants: {args.variants}")
    print(f"Captures root: {args.captures_root}")
    print(f"Render root: {args.render_root}\n")

    print("=== Sample selection ===")
    if args.explicit_sample_dirs is not None:
        chosen = list(args.explicit_sample_dirs)
        only_v0, only_v1 = set(), set()
        # Validate all requested samples exist for both variants
        for v in args.variants:
            for sd in chosen:
                npz = os.path.join(args.captures_root, v, "validation", sd, "attention.npz")
                if not os.path.exists(npz):
                    raise FileNotFoundError(
                        f"Explicit sample dir not found in captures: {npz}. "
                        f"Cannot render {sd} for variant {v}."
                    )
        print(f"  Explicit selection ({len(chosen)} samples — overrides --seed/--n_samples)")
        for sd in chosen:
            print(f"    {sd}")
    else:
        chosen, only_v0, only_v1 = select_samples(
            args.captures_root, args.variants, args.seed, args.n_samples,
        )

    # Persist selection log alongside the renders
    selection_log = {
        "seed": args.seed,
        "n_samples_requested": args.n_samples,
        "selected_sample_dir_names": chosen,
        "missing_in_qdora_but_present_in_qlora": sorted(only_v0)[:20],
        "missing_in_qlora_but_present_in_qdora": sorted(only_v1)[:20],
        "note": "Sample IDs are dir-name slots (sample_<i>). The image_id per slot is in each NPZ.",
    }

    for variant in args.variants:
        print(f"\n=== Rendering variant: {variant} ===")
        for i, sample_dir in enumerate(chosen):
            try:
                out_dir = render_one_sample(
                    args.captures_root, args.render_root, variant, sample_dir,
                )
                print(f"  [{i+1}/{len(chosen)}] {variant}/{sample_dir} → {out_dir}")
            except Exception as e:
                print(f"  [{i+1}/{len(chosen)}] {variant}/{sample_dir} FAILED: {e}")
                traceback.print_exc()

    # Save selection log at render_root
    os.makedirs(args.render_root, exist_ok=True)
    with open(os.path.join(args.render_root, "selection_log.json"), "w") as f:
        json.dump(selection_log, f, indent=2)
    print(f"\n→ wrote {os.path.join(args.render_root, 'selection_log.json')}")
    print(f"\nDone. Renders at {args.render_root}/{{qlora,qdora}}/sample_*/")


if __name__ == "__main__":
    main()
