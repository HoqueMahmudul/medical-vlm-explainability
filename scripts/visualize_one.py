"""
visualize_one.py — quick CPU sanity-check renderer for one captured NPZ.
=======================================================================
Loads a per-image NPZ from `attention_explainability.py` and renders a
multi-panel summary PNG so a human can eyeball the heatmap quality without
waiting for the full Step 3 visualization pipeline.

NOT a Step 3 implementation — Step 3 (Tasks 3.1-3.5) is a separate, more
polished pipeline. The functions here (`generate_word_heatmaps`,
`render_summary`) are reusable and the Step 3 script can lift directly.

Default layer band for the sanity render: last 4 decoder layers (literature
prior). After Step 2 entropy analysis selects empirical layers per variant,
pass `--layers 12,13,14` etc. to override.

USAGE
    python visualize_one.py path/to/sample_0/attention.npz
    python visualize_one.py path/to/sample_0/attention.npz --out my_viz.png
    python visualize_one.py path/to/sample_0/attention.npz --layers 12,13,14
"""

import argparse
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Reuse Otsu+connected-components bbox + heatmap upsampling from the capture script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_explainability import attention_to_heatmap, heatmap_to_bbox

# Stoplist matches PDF Task 2.1 — function words excluded from "content word" set
STOPLIST = {
    "a", "an", "the", "of", "in", "on", "with", "and", "or", "is", "are",
    "was", "were", "to", "for", "this", "that", "shows", "showing", "image",
    ",", ".", ":", ";",  # standalone punctuation tokens
}


# ---------------------------------------------------------------------------
# PDF Task 3.1 — per-word heatmap function (reusable in Step 3)
# ---------------------------------------------------------------------------
def generate_word_heatmaps(
    npz, layers, stoplist, target_size_wh,
):
    """Returns {word: heatmap (H, W) float32 in [0,1]} for content words only.

    target_size_wh: (W, H) per cv2 convention. Caller must convert from
    (H, W) numpy convention if needed.
    """
    attn = npz["attention"]  # (num_layers, num_heads, num_gen, 729) fp16
    caption_words = json.loads(str(npz["caption_words_json"]))

    heatmaps = {}
    for word_struct in caption_words:
        word = word_struct["word"]
        if word.lower().strip() in stoplist:
            continue
        token_indices = word_struct["token_indices"]

        # Slice → average across (selected layers, all heads, all sub-tokens of word)
        sliced = attn[layers][:, :, token_indices, :].astype(np.float32)
        attn_vec = sliced.mean(axis=(0, 1, 2))  # (729,)

        # Re-normalize over the 729 visual tokens (the original attention sum
        # also covered text + tile tokens, so this slice's sum is < 1)
        s = float(attn_vec.sum())
        if s > 0:
            attn_vec = attn_vec / s

        # Reshape 27×27 → bilinear upsample → min-max normalize
        heatmap = attention_to_heatmap(attn_vec, target_size_wh)
        heatmaps[word] = heatmap

    return heatmaps


# ---------------------------------------------------------------------------
# Visualization — partial Task 3.3 (sanity-grade, not publication-grade)
# ---------------------------------------------------------------------------
def overlay_heatmap_on_grayscale(image_array, heatmap, alpha=0.5, cmap="viridis"):
    """Render a colormapped heatmap over the image at given alpha. Returns RGB uint8."""
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    gray3 = np.stack([gray, gray, gray], axis=-1)

    cmap_fn = plt.colormaps.get_cmap(cmap)
    colored = (cmap_fn(np.clip(heatmap, 0, 1))[..., :3] * 255).astype(np.uint8)

    blended = (gray3.astype(np.float32) * (1 - alpha) +
               colored.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_bbox_on_image(image_array, bbox, color=(255, 0, 0), thickness=3):
    """bbox is (x_min, y_min, x_max, y_max) per heatmap_to_bbox spec."""
    canvas = image_array.copy()
    if bbox is None:
        return canvas
    x_min, y_min, x_max, y_max = bbox
    cv2.rectangle(canvas, (x_min, y_min), (x_max, y_max), color, thickness)
    return canvas


def render_summary(npz_path, out_path, layers=None, max_per_word_panels=4):
    """Multi-panel: original | summary heatmap | bbox | top-N per-word heatmaps."""
    npz = np.load(npz_path, allow_pickle=False)

    image_path = str(npz["image_path"])
    image = Image.open(image_path).convert("RGB")
    image_arr = np.array(image)
    H, W = image_arr.shape[:2]
    target_size_wh = (W, H)

    # Default: last 4 decoder layers (literature prior)
    num_layers = npz["attention"].shape[0]
    if layers is None:
        layers = list(range(max(0, num_layers - 4), num_layers))

    word_heatmaps = generate_word_heatmaps(npz, layers, STOPLIST, target_size_wh)

    caption_text = str(npz["caption_text"])
    ground_truth = str(npz["ground_truth"])
    image_id = str(npz["image_id"])

    if not word_heatmaps:
        print(f"[WARN] No content words found. Caption: {caption_text!r}")
        word_heatmaps = {"<no-content-word>": np.zeros((H, W), dtype=np.float32)}

    # Summary heatmap = max-aggregated across content words
    h_stack = np.stack(list(word_heatmaps.values()))
    summary_heatmap = h_stack.max(axis=0)

    # Summary bbox derived from summary heatmap
    summary_bbox = heatmap_to_bbox(summary_heatmap)

    # Pick a few per-word panels (first N content words)
    word_items = list(word_heatmaps.items())[:max_per_word_panels]

    n_per_word = len(word_items)
    n_cols = max(3 + n_per_word, 4)

    fig = plt.figure(figsize=(n_cols * 4, 6))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[5, 1])

    # Row 0: panels
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(image_arr)
    ax_orig.set_title("Original")
    ax_orig.axis("off")

    ax_heat = fig.add_subplot(gs[0, 1])
    ax_heat.imshow(overlay_heatmap_on_grayscale(image_arr, summary_heatmap))
    ax_heat.set_title("Summary heatmap (max across content words)")
    ax_heat.axis("off")

    ax_bbox = fig.add_subplot(gs[0, 2])
    ax_bbox.imshow(draw_bbox_on_image(image_arr, summary_bbox))
    ax_bbox.set_title(f"Summary bbox: {summary_bbox}")
    ax_bbox.axis("off")

    for i, (word, hm) in enumerate(word_items):
        ax = fig.add_subplot(gs[0, 3 + i])
        ax.imshow(overlay_heatmap_on_grayscale(image_arr, hm))
        ax.set_title(f"'{word}'")
        ax.axis("off")

    # Row 1: caption text spanning all columns
    ax_text = fig.add_subplot(gs[1, :])
    ax_text.axis("off")
    text_lines = [
        f"image_id: {image_id}",
        f"GT:  {ground_truth}" if ground_truth else "GT:  (none — CLEF set)",
        f"GEN: {caption_text}",
        f"layers (decoder, 0-indexed) used for heatmap: {layers}",
    ]
    ax_text.text(0.01, 0.95, "\n".join(text_lines),
                 family="monospace", fontsize=9, va="top", ha="left",
                 transform=ax_text.transAxes)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Caption: {caption_text}")
    print(f"  Content words used: {list(word_heatmaps.keys())}")
    print(f"  Layers used: {layers}")
    print(f"  Summary bbox (x_min,y_min,x_max,y_max): {summary_bbox}")
    print(f"  Saved: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz_path", help="Path to a per-image attention.npz")
    p.add_argument("--out", default=None,
                   help="Output PNG path. Defaults to <npz_dir>/visualize_one.png")
    p.add_argument("--layers", default=None,
                   help="Comma-separated decoder layer indices to average. "
                        "Default: last 4 layers of the attention tensor.")
    p.add_argument("--max_per_word_panels", type=int, default=4)
    args = p.parse_args()

    layers = None
    if args.layers:
        layers = [int(x) for x in args.layers.split(",")]

    out_path = args.out or os.path.join(os.path.dirname(args.npz_path), "visualize_one.png")
    render_summary(args.npz_path, out_path, layers=layers,
                   max_per_word_panels=args.max_per_word_panels)


if __name__ == "__main__":
    main()
