"""
clef_render.py — paper-quality rendering of CLEF captures (CPU-only, separable).
================================================================================
Reads NPZs produced by clef_capture.py and renders 7 layer configurations + 1
overview per (image, variant) at paper-quality 300 DPI.

Differences from render_layer_comparison.py:
  - No GT field anywhere (CLEF set has no ground truth) — caption strip only
    shows image_id and generated caption
  - Larger figure size + 300 DPI for paper insertion
  - Reads from captures/{variant}/clef/sample_<image_id>/attention.npz
    (NOT validation/sample_<index>/)
  - Top-level rendering manifest documents directory layout, params, hardware,
    deps, and timestamps

Layer configurations (same 7 as the validation 1.5 review):
  L5, L9, {5,9} avg, L10, L16, L23, {20-23} avg

USAGE
    python clef_render.py
    python clef_render.py --variants qlora qdora
    python clef_render.py --dpi 300 --figscale 5

OUTPUT
    rendering/clef/
      manifest.json              ← top-level documentation of layout, params, etc.
      {variant}/
        sample_<image_id>/
          L5.png, L9.png, L5_9_avg.png, L10.png, L16.png, L23.png, L20-23_avg.png
          overview.png
          metadata.json          ← image_id, generated_caption, per-config bbox, render params
"""

import argparse
import glob
import json
import os
import sys
import time
import traceback

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Reuse the σ=8 smoothed bbox + heatmap upsample (from the production explainability module)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_explainability import attention_to_heatmap, heatmap_to_bbox

STOPLIST = {
    "a", "an", "the", "of", "in", "on", "with", "and", "or", "is", "are",
    "was", "were", "to", "for", "this", "that", "shows", "showing", "image",
    ",", ".", ":", ";",
}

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
        ("L2",            [2]),
        ("L8",            [8]),
        ("L14",           [14]),
        ("L15",           [15]),
        ("L16",           [16]),
        ("L14_15_16_avg", [14, 15, 16]),
        ("L22",           [22]),
        ("L24-27_avg",    [24, 25, 26, 27]),
    ],
}
# Bound to the 0.5B set as a default — overridden in main() based on --model_size
LAYER_CONFIGS = LAYER_CONFIGS_BY_SIZE["0.5b"]


def per_word_heatmaps_at_layers(npz, layers, target_size_wh):
    attn = npz["attention"].astype(np.float32)
    caption_words = json.loads(str(npz["caption_words_json"]))
    out = {}
    for w in caption_words:
        if w["word"].lower().strip() in STOPLIST:
            continue
        token_indices = w["token_indices"]
        sliced = attn[layers][:, :, token_indices, :]
        attn_vec = sliced.mean(axis=(0, 1, 2))
        s = float(attn_vec.sum())
        if s > 0:
            attn_vec = attn_vec / s
        out[w["word"]] = attention_to_heatmap(attn_vec, target_size_wh)
    return out


def overlay_heatmap(image_arr, heatmap, alpha=0.5, cmap="viridis"):
    gray = cv2.cvtColor(image_arr, cv2.COLOR_RGB2GRAY)
    gray3 = np.stack([gray, gray, gray], axis=-1)
    cmap_fn = plt.colormaps.get_cmap(cmap)
    colored = (cmap_fn(np.clip(heatmap, 0, 1))[..., :3] * 255).astype(np.uint8)
    blended = (gray3.astype(np.float32) * (1 - alpha) +
               colored.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_bbox(image_arr, bbox, color=(255, 0, 0), thickness=4):
    canvas = image_arr.copy()
    if bbox is None:
        return canvas
    x_min, y_min, x_max, y_max = bbox
    cv2.rectangle(canvas, (x_min, y_min), (x_max, y_max), color, thickness)
    return canvas


def render_one_config(npz, image_arr, image_size_wh, config_name, layers,
                      out_path, dpi, figscale, max_per_word_panels=4):
    """visualize_one.png-style layout — Original | Heatmap | Bbox | per-word panels.
    Caption strip below has image_id and generated caption only (NO GT)."""
    word_heatmaps = per_word_heatmaps_at_layers(npz, layers, image_size_wh)
    caption_text = str(npz["caption_text"])
    image_id = str(npz["image_id"])

    if not word_heatmaps:
        word_heatmaps = {"<no-content-word>":
                         np.zeros((image_arr.shape[0], image_arr.shape[1]),
                                  dtype=np.float32)}

    summary_heatmap = np.stack(list(word_heatmaps.values())).max(axis=0)
    summary_bbox = heatmap_to_bbox(summary_heatmap)  # σ=8 smoothed Otsu

    word_items = list(word_heatmaps.items())[:max_per_word_panels]
    n_panels = 3 + len(word_items)

    fig = plt.figure(figsize=(n_panels * figscale, figscale * 1.5), dpi=dpi)
    gs = fig.add_gridspec(2, n_panels, height_ratios=[5, 1])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(image_arr); ax.set_title("Original", fontsize=12); ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(overlay_heatmap(image_arr, summary_heatmap))
    ax.set_title(f"Summary heatmap [{config_name}]", fontsize=12); ax.axis("off")

    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(draw_bbox(image_arr, summary_bbox))
    ax.set_title(f"Bounding box: {summary_bbox}", fontsize=12); ax.axis("off")

    for i, (word, hm) in enumerate(word_items):
        ax = fig.add_subplot(gs[0, 3 + i])
        ax.imshow(overlay_heatmap(image_arr, hm))
        ax.set_title(f"'{word}'", fontsize=12); ax.axis("off")

    ax_text = fig.add_subplot(gs[1, :])
    ax_text.axis("off")
    ax_text.text(
        0.01, 0.95,
        "\n".join([
            f"image_id: {image_id}",
            f"GEN: {caption_text}",
            f"layer config: {config_name}  (decoder layers used: {layers})",
            f"bbox derivation: σ=8 px Gaussian smoothing → Otsu → connected components → most-attended-component",
        ]),
        family="monospace", fontsize=10, va="top", ha="left",
        transform=ax_text.transAxes,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return summary_bbox


# ---------------------------------------------------------------------------
# PREVIOUS render_overview (kept for traceability; was used to produce the 0.5B
# CLEF renders dated 2026-04-26 at 0.5b/rendering/clef/. Replaced 2026-05-02
# with a square-grid layout, full-form panel labels, and a stripped caption
# strip per user request. Uncomment + remove the new function below to revert.)
# ---------------------------------------------------------------------------
# def render_overview(npz, image_arr, image_size_wh, configs, out_path, dpi, figscale,
#                     image_id, caption_text):
#     """8-panel overview: Original + 7 layer configs as summary heatmap+bbox.
#     Caption strip below — NO GT line (CLEF set has none)."""
#     cols, rows = 4, 2
#     fig = plt.figure(figsize=(cols * figscale * 1.2, rows * figscale * 1.2 + 1.5), dpi=dpi)
#     gs = fig.add_gridspec(rows + 1, cols, height_ratios=[*([5] * rows), 1])
#
#     ax = fig.add_subplot(gs[0, 0])
#     ax.imshow(image_arr); ax.set_title("Original", fontsize=14); ax.axis("off")
#
#     for idx, (config_name, layers) in enumerate(configs):
#         slot = idx + 1
#         r, c = slot // cols, slot % cols
#         ax = fig.add_subplot(gs[r, c])
#
#         word_heatmaps = per_word_heatmaps_at_layers(npz, layers, image_size_wh)
#         if not word_heatmaps:
#             word_heatmaps = {"<no-content-word>":
#                              np.zeros((image_arr.shape[0], image_arr.shape[1]),
#                                       dtype=np.float32)}
#         summary = np.stack(list(word_heatmaps.values())).max(axis=0)
#         bbox = heatmap_to_bbox(summary)
#
#         canvas = overlay_heatmap(image_arr, summary)
#         canvas = draw_bbox(canvas, bbox, color=(255, 0, 0), thickness=4)
#         ax.imshow(canvas)
#         ax.set_title(f"{config_name}  (layers={layers})\nbbox: {bbox}", fontsize=12)
#         ax.axis("off")
#
#     ax_text = fig.add_subplot(gs[-1, :])
#     ax_text.axis("off")
#     ax_text.text(
#         0.01, 0.95,
#         "\n".join([
#             f"image_id: {image_id}",
#             f"GEN: {caption_text}",
#             f"Each panel: summary heatmap (max across content words) + bbox (σ=8 smoothed Otsu).",
#         ]),
#         family="monospace", fontsize=11, va="top", ha="left",
#         transform=ax_text.transAxes,
#     )
#
#     plt.tight_layout()
#     fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
#     plt.close(fig)


# ---------------------------------------------------------------------------
# NEW render_overview (added 2026-05-02): square-grid layout, full-form labels,
# stripped caption strip (no Ground Truth field, no Panel Legend block).
# Auto-fits panel count: 9 panels → 3x3, 8 panels → 3x3 with 1 unused slot.
# ---------------------------------------------------------------------------
def render_overview(npz, image_arr, image_size_wh, configs, out_path, dpi, figscale,
                    image_id, caption_text):
    """Square-grid overview: original image + one panel per layer configuration.
    Caption strip below shows Image ID and Predicted Caption only — NO Ground
    Truth (CLEF test set has no GT) and NO Panel Legend (titles are self-describing).
    """
    import math

    n_panels = len(configs) + 1  # +1 for the original image
    cols = math.ceil(math.sqrt(n_panels))
    rows = math.ceil(n_panels / cols)

    fig = plt.figure(figsize=(cols * figscale * 1.2, rows * figscale * 1.2 + 1.5), dpi=dpi)
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[*([5] * rows), 1.2])

    # Panel 1: original image
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(image_arr)
    ax_orig.set_title("Panel 1: Original Image", fontsize=13, fontweight="bold")
    ax_orig.axis("off")

    for idx, (config_name, layers) in enumerate(configs):
        slot = idx + 1  # slot 0 is original; configs start at slot 1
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
            fontsize=12, fontweight="bold",
        )
        ax.axis("off")

    # Hide unused grid slots (e.g., 0.5B has 7 configs + 1 original = 8 panels in a 3x3 grid)
    for s in range(n_panels, rows * cols):
        r, c = s // cols, s % cols
        ax_blank = fig.add_subplot(gs[r, c])
        ax_blank.axis("off")

    # Caption strip: full-form labels, no Ground Truth, no Panel Legend
    ax_text = fig.add_subplot(gs[-1, :])
    ax_text.axis("off")
    ax_text.text(
        0.01, 0.92,
        "\n".join([
            f"Image ID:           {image_id}",
            f"Predicted Caption:  {caption_text}",
        ]),
        family="monospace", fontsize=12, va="top", ha="left",
        transform=ax_text.transAxes, wrap=True,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def render_one_sample(captures_root, render_root, variant, image_id, dpi, figscale):
    npz_path = os.path.join(captures_root, variant, "clef",
                            f"sample_{image_id}", "attention.npz")
    npz = np.load(npz_path, allow_pickle=False)

    image_path = str(npz["image_path"])
    image_pil = Image.open(image_path).convert("RGB")
    image_arr = np.array(image_pil)
    image_size_wh = (image_pil.size[0], image_pil.size[1])
    caption_text = str(npz["caption_text"])

    out_dir = os.path.join(render_root, variant, f"sample_{image_id}")
    os.makedirs(out_dir, exist_ok=True)

    metadata = {
        "image_id": image_id,
        "image_path": image_path,
        "image_size_HW": [image_arr.shape[0], image_arr.shape[1]],
        "generated_caption": caption_text,
        "variant": variant,
        "rendering_params": {
            "bbox_smoothing_sigma": 8.0,
            "bbox_min_area_frac": 0.01,
            "max_per_word_panels": 4,
            "stoplist_size": len(STOPLIST),
            "colormap": "viridis",
            "alpha_overlay": 0.5,
            "dpi": dpi,
            "figscale": figscale,
        },
        "per_config_bboxes": {},
    }

    for config_name, layers in LAYER_CONFIGS:
        out_path = os.path.join(out_dir, f"{config_name}.png")
        bbox = render_one_config(
            npz, image_arr, image_size_wh, config_name, layers,
            out_path, dpi=dpi, figscale=figscale,
        )
        metadata["per_config_bboxes"][config_name] = {
            "layers": layers,
            "bbox_xyxy": list(bbox) if bbox is not None else None,
        }

    overview_path = os.path.join(out_dir, "overview.png")
    render_overview(
        npz, image_arr, image_size_wh, LAYER_CONFIGS, overview_path,
        dpi=dpi, figscale=figscale,
        image_id=image_id, caption_text=caption_text,
    )

    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return out_dir


def write_top_level_manifest(render_root, captures_root, variants, dpi, figscale):
    """Top-level rendering/clef/manifest.json documenting layout + params."""
    deps = {}
    hardware = {}
    for v in variants:
        cap_dir = os.path.join(captures_root, v, "clef")
        dep_path = os.path.join(cap_dir, "dependency_versions.json")
        if os.path.exists(dep_path):
            deps[v] = json.load(open(dep_path))
            hardware[v] = deps[v].get("gpu_name", "unknown")

    manifest = {
        "purpose": "CLEF 8-image submission renders (paper-quality, no GT field per CLEF spec)",
        "rendering_timestamp_unix": int(time.time()),
        "directory_layout": {
            "rendering/clef/manifest.json": "this file",
            "rendering/clef/{variant}/sample_<image_id>/L*.png": "per-config full visualize_one.png-style render",
            "rendering/clef/{variant}/sample_<image_id>/overview.png": "8-panel overview (original + 7 configs)",
            "rendering/clef/{variant}/sample_<image_id>/metadata.json": "per-image metadata: image_id, caption, bbox per config, render params",
            "captures/{variant}/clef/sample_<image_id>/attention.npz": "source NPZ from clef_capture.py",
            "captures/{variant}/clef/manifest.csv": "capture-side manifest (image_id, generated_caption, npz_path)",
            "captures/{variant}/clef/{module_paths,resolved_token_ids,dependency_versions,capture_config}.json": "per-variant verification gate outputs",
        },
        "layer_configurations_rendered": [
            {"name": cn, "layers": ls} for cn, ls in LAYER_CONFIGS
        ],
        "render_parameters": {
            "bbox_smoothing_sigma": 8.0,
            "bbox_min_area_frac": 0.01,
            "max_per_word_panels": 4,
            "stoplist_size": len(STOPLIST),
            "colormap": "viridis",
            "alpha_overlay": 0.5,
            "dpi": dpi,
            "figscale": figscale,
            "no_ground_truth_field": True,
        },
        "variants_rendered": variants,
        "hardware_used_per_variant": hardware,
        "dependency_versions_per_variant": deps,
        "stoplist": sorted(STOPLIST),
        "selected_layers_locked": False,
        "selected_layers_files": "rendering/clef/manifest.json explicitly does NOT lock production layer choice. The 7 configs are rendered for review; selected_layers_qlora.json + selected_layers_qdora.json will be written separately AFTER manual review of all 8 × 2 × 8 = 128 renders.",
    }
    out = os.path.join(render_root, "manifest.json")
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"→ wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"],
                   help="Used to namespace default captures_root/render_root.")
    p.add_argument("--captures_root", default=None,
                   help="Default: results/explainability/{model_size}/captures")
    p.add_argument("--render_root", default=None,
                   help="Default: results/explainability/{model_size}/rendering/clef")
    p.add_argument("--variants", nargs="+", default=["qlora", "qdora"])
    p.add_argument("--dpi", type=int, default=300, help="DPI for paper-quality output")
    p.add_argument("--figscale", type=float, default=5.0,
                   help="Per-panel size scale (figsize multiplier).")
    args = p.parse_args()
    base = "/projects/bfxe/mhoque/imageclefmed2026/results/explainability"
    if args.captures_root is None:
        args.captures_root = f"{base}/{args.model_size}/captures"
    if args.render_root is None:
        args.render_root = f"{base}/{args.model_size}/rendering/clef"

    # Resolve per-model-size layer configurations and bind to module-level
    global LAYER_CONFIGS
    if args.model_size not in LAYER_CONFIGS_BY_SIZE:
        raise ValueError(
            f"No LAYER_CONFIGS defined for model_size={args.model_size}. "
            f"Add an entry to LAYER_CONFIGS_BY_SIZE in clef_render.py."
        )
    LAYER_CONFIGS = LAYER_CONFIGS_BY_SIZE[args.model_size]

    print(f"=== clef_render.py ===")
    print(f"Model size: {args.model_size}")
    print(f"Layer configs: {[c[0] for c in LAYER_CONFIGS]}")
    print(f"DPI: {args.dpi}")
    print(f"Figscale: {args.figscale}")
    print(f"Variants: {args.variants}")
    print(f"Captures root: {args.captures_root}")
    print(f"Render root: {args.render_root}\n")

    for variant in args.variants:
        cap_dir = os.path.join(args.captures_root, variant, "clef")
        if not os.path.isdir(cap_dir):
            print(f"  SKIP {variant}: no captures at {cap_dir}")
            continue

        sample_dirs = sorted(glob.glob(os.path.join(cap_dir, "sample_*", "attention.npz")))
        image_ids = [os.path.basename(os.path.dirname(p)).removeprefix("sample_") for p in sample_dirs]

        print(f"\n=== Rendering variant: {variant} ({len(image_ids)} images) ===")
        for i, image_id in enumerate(image_ids):
            try:
                out_dir = render_one_sample(
                    args.captures_root, args.render_root, variant, image_id,
                    args.dpi, args.figscale,
                )
                print(f"  [{i+1}/{len(image_ids)}] {variant}/{image_id} → {out_dir}")
            except Exception as e:
                print(f"  [{i+1}/{len(image_ids)}] {variant}/{image_id} FAILED: {e}")
                traceback.print_exc()

    write_top_level_manifest(args.render_root, args.captures_root, args.variants,
                              args.dpi, args.figscale)
    print(f"\nDone. Renders at {args.render_root}/{{qlora,qdora}}/sample_*/")


if __name__ == "__main__":
    main()
