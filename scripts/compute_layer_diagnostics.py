"""
compute_layer_diagnostics.py — Phase 1 of the explainability pipeline.
======================================================================
For each decoder layer, compute three register-vs-grounding diagnostics
across all validation NPZs:

  1. Pairwise word-vector correlation
       For each image, average attention[layer] over heads + sub-tokens to get
       one (729,) vector per content word. Compute Pearson correlation between
       all word-vector pairs. Aggregate to mean ± std across all (image, pair)
       combinations.
       Interpretation:
           ~1.0 → all words attend to same patches (REGISTER pattern)
           ~0.0 → words attend to different patches (GROUNDING pattern)

  2. Top-K Jaccard overlap (K=10)
       For each image, get the top-K patches per content word. Compute Jaccard
       overlap between all word-pairs' top-K sets. Aggregate.
       Interpretation:
           ~1.0 → identical top-K patches across words (REGISTER)
           ~0.0 → disjoint top-K patches (GROUNDING)

  3. Peak-to-mean ratio
       Per content word per layer: max(attn_vec) / mean(attn_vec). Aggregate.
       Interpretation:
           High (>20)  → concentrated peaks (sharp focus, either register or grounding)
           Low  (<5)   → diffuse attention
       Use this in conjunction with (1) and (2) to distinguish:
           High p2m + high corr → REGISTER (sharp peaks at fixed positions)
           High p2m + low  corr → GROUNDING (sharp peaks at varying positions)
           Low  p2m            → DIFFUSE (no clear focus)

PHASE 1 — analysis only, no rendering.

Outputs (per variant):
    {analysis_root}/{variant}/
        layer_diagnostics.csv
            columns: layer, pairwise_corr_mean, pairwise_corr_std,
                     topk_jaccard_mean, topk_jaccard_std,
                     peak_to_mean_mean, peak_to_mean_std,
                     n_image_observations
        top_patches_per_layer.json
            per-layer top-K most-frequent patch positions across all
            (image, content-word) → top-5 lists in the validation set.
            Concentration metric per layer reveals register vs grounding.

USAGE
    python compute_layer_diagnostics.py --variant qlora
    python compute_layer_diagnostics.py --variant qdora
"""

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

# Match the stoplist in compute_layer_entropy.py exactly
STOPLIST = {
    "a", "an", "the", "of", "in", "on", "with", "and", "or", "is", "are",
    "was", "were", "to", "for", "this", "that", "shows", "showing", "image",
    ",", ".", ":", ";",
}

K_TOP = 10
TOP_PATCHES_K = 5  # patches per word per layer to track for top_patches_per_layer.json
TOP_PATCHES_KEEP = 30  # how many most-frequent patches to keep per layer in JSON


def content_word_indices(caption_words):
    """Returns list of (word_str, [token_indices]) tuples for content words only."""
    out = []
    for w in caption_words:
        if w["word"].lower().strip() in STOPLIST:
            continue
        out.append((w["word"], w["token_indices"]))
    return out


def per_word_vectors(attn_layer, content_words):
    """Build (num_content_words, 729) matrix for a single layer.

    attn_layer: (num_heads, num_gen, 729) np.float32
    content_words: list of (word_str, token_indices)
    """
    rows = []
    for word, tok_idx in content_words:
        v = attn_layer[:, tok_idx, :].mean(axis=(0, 1))  # (729,)
        s = v.sum()
        if s > 0:
            v = v / s
        rows.append(v)
    return np.stack(rows) if rows else np.zeros((0, attn_layer.shape[-1]), dtype=np.float32)


def pairwise_correlations(matrix):
    """Mean and std of all pairwise Pearson correlations between rows."""
    n = matrix.shape[0]
    if n < 2:
        return np.nan, np.nan
    # numpy corrcoef returns (n, n) symmetric, take upper triangle off-diagonal
    C = np.corrcoef(matrix)
    iu = np.triu_indices(n, k=1)
    pairs = C[iu]
    return float(pairs.mean()), float(pairs.std())


def topk_jaccards(matrix, k=K_TOP):
    """Pairwise Jaccard between top-k positions across rows."""
    n = matrix.shape[0]
    if n < 2:
        return np.nan, np.nan
    topk_sets = [set(np.argsort(-matrix[i])[:k].tolist()) for i in range(n)]
    js = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = topk_sets[i], topk_sets[j]
            js.append(len(a & b) / max(1, len(a | b)))
    return float(np.mean(js)), float(np.std(js))


def peak_to_means(matrix):
    """Per-row max/mean ratio (concentration). Returns mean and std across rows."""
    if matrix.shape[0] == 0:
        return np.nan, np.nan
    means = matrix.mean(axis=1)
    means = np.where(means > 0, means, 1e-10)
    p2m = matrix.max(axis=1) / means
    return float(p2m.mean()), float(p2m.std())


def per_image_diagnostics(npz_path):
    """For one NPZ, compute per-layer diagnostics and per-layer top-K patches.

    Returns dict with:
        per_layer:  list of dicts, one per layer, with the three metrics
        top_patches_per_layer: dict {layer_idx: list of (patch_id, count) — counts
                                     of how often each patch appears in top-TOP_PATCHES_K
                                     across content words for THIS image}
    """
    npz = np.load(npz_path, allow_pickle=False)
    attn = npz["attention"].astype(np.float32)  # (num_layers, num_heads, num_gen, 729)
    caption_words = json.loads(str(npz["caption_words_json"]))

    cw = content_word_indices(caption_words)
    if not cw:
        return None

    num_layers = attn.shape[0]
    per_layer = []
    top_patches_per_layer = {}

    for L in range(num_layers):
        word_matrix = per_word_vectors(attn[L], cw)
        corr_m, corr_s = pairwise_correlations(word_matrix)
        jac_m, jac_s = topk_jaccards(word_matrix, k=K_TOP)
        p2m_m, p2m_s = peak_to_means(word_matrix)

        per_layer.append({
            "layer": L,
            "n_content_words": len(cw),
            "corr_m": corr_m, "corr_s": corr_s,
            "jac_m": jac_m,  "jac_s": jac_s,
            "p2m_m": p2m_m,  "p2m_s": p2m_s,
        })

        # Track top-TOP_PATCHES_K patches per word at this layer
        layer_top_patches = []
        for row in word_matrix:
            layer_top_patches.extend(np.argsort(-row)[:TOP_PATCHES_K].tolist())
        top_patches_per_layer[L] = layer_top_patches

    return {
        "image_id": str(npz["image_id"]),
        "n_content_words": len(cw),
        "per_layer": per_layer,
        "top_patches_per_layer": top_patches_per_layer,
    }


def aggregate_diagnostics_csv(per_image_records, num_layers):
    """Aggregate per-image per-layer metrics to per-layer mean ± std across images.

    For each layer, we have N values of corr_m/jac_m/p2m_m (one per image).
    The aggregated mean is mean over images; std is std over images.
    """
    rows = []
    for L in range(num_layers):
        # collect per-image per-layer values
        corr_vals = [r["per_layer"][L]["corr_m"] for r in per_image_records
                     if not np.isnan(r["per_layer"][L]["corr_m"])]
        jac_vals = [r["per_layer"][L]["jac_m"] for r in per_image_records
                    if not np.isnan(r["per_layer"][L]["jac_m"])]
        p2m_vals = [r["per_layer"][L]["p2m_m"] for r in per_image_records
                    if not np.isnan(r["per_layer"][L]["p2m_m"])]

        rows.append({
            "layer": L,
            "pairwise_corr_mean": float(np.mean(corr_vals)) if corr_vals else float("nan"),
            "pairwise_corr_std":  float(np.std(corr_vals))  if corr_vals else float("nan"),
            "topk_jaccard_mean":  float(np.mean(jac_vals))  if jac_vals  else float("nan"),
            "topk_jaccard_std":   float(np.std(jac_vals))   if jac_vals  else float("nan"),
            "peak_to_mean_mean":  float(np.mean(p2m_vals))  if p2m_vals  else float("nan"),
            "peak_to_mean_std":   float(np.std(p2m_vals))   if p2m_vals  else float("nan"),
            "n_image_observations": len(corr_vals),
        })
    return pd.DataFrame(rows)


def aggregate_top_patches(per_image_records, num_layers, keep_n=TOP_PATCHES_KEEP):
    """Across all images, count how often each patch appears in any content
    word's top-TOP_PATCHES_K. Returns per-layer ranked list + diversity metrics.

    This is the register-vs-grounding signature aggregator: a register layer
    will have a few patches dominating the count distribution; a grounding
    layer will have a long-tailed distribution with many distinct patches.

    Diversity metrics added per layer:
      - unique_patches_in_any_top5: count of distinct (row, col) positions
            that appear in ANY content word's top-K across all images.
            Grounding → many (high diversity); Register → few.
      - patch_distribution_entropy: Shannon entropy of patch frequency dist.
            Higher → more uniformly spread; lower → concentrated on few patches.
      - concentration_topk: fraction of all top-K entries covered by the
            top-keep_n patches. Higher → fewer patches dominate.
    """
    out_per_layer = {}
    for L in range(num_layers):
        c = Counter()
        for r in per_image_records:
            c.update(r["top_patches_per_layer"][L])
        total_top_entries = sum(c.values())
        ranked = c.most_common(keep_n)
        kept_count_sum = sum(cnt for _, cnt in ranked)

        # Diversity metrics over the FULL Counter (not just top-keep_n)
        unique_patches = len(c)
        if total_top_entries > 0:
            counts_arr = np.array([cnt for _, cnt in c.items()], dtype=np.float64)
            probs = counts_arr / counts_arr.sum()
            patch_dist_entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        else:
            patch_dist_entropy = 0.0

        out_per_layer[str(L)] = {
            "top_patches": [
                {
                    "patch_id": int(pid),
                    "row": int(pid // 27),
                    "col": int(pid % 27),
                    "count": int(cnt),
                    "frequency": float(cnt) / max(1, total_top_entries),
                }
                for pid, cnt in ranked
            ],
            "unique_patches_in_any_top5": unique_patches,
            "patch_distribution_entropy": patch_dist_entropy,
            "concentration_topk": float(kept_count_sum) / max(1, total_top_entries),
            "total_top_entries_across_images": total_top_entries,
        }
    return out_per_layer


def run_variant(variant, captures_root, analysis_root, split="validation"):
    captures_variant_root = os.path.join(captures_root, variant)
    analysis_variant_root = os.path.join(analysis_root, variant)
    os.makedirs(analysis_variant_root, exist_ok=True)

    pattern = os.path.join(captures_variant_root, split, "sample_*", "attention.npz")
    npz_paths = sorted(glob.glob(pattern))
    if not npz_paths:
        raise FileNotFoundError(f"No NPZs at {pattern}")

    print(f"\n=== {variant.upper()}: {len(npz_paths)} {split} NPZs ===")
    print(f"  Stoplist size: {len(STOPLIST)}")
    print(f"  K (top-K Jaccard): {K_TOP}")
    print(f"  TOP_PATCHES_K (per word, per layer): {TOP_PATCHES_K}")
    print(f"  TOP_PATCHES_KEEP (most-frequent patches per layer in JSON): {TOP_PATCHES_KEEP}")

    per_image_records = []
    num_layers = None
    for i, p in enumerate(npz_paths):
        rec = per_image_diagnostics(p)
        if rec is None:
            continue
        per_image_records.append(rec)
        if num_layers is None:
            num_layers = len(rec["per_layer"])
        if (i + 1) % 100 == 0:
            print(f"  processed {i+1}/{len(npz_paths)}")

    print(f"  {len(per_image_records)} images contributed (with content words)")

    # CSV
    df = aggregate_diagnostics_csv(per_image_records, num_layers)
    csv_path = os.path.join(analysis_variant_root, "layer_diagnostics.csv")
    df.to_csv(csv_path, index=False)
    print(f"  → wrote {csv_path}")
    print(f"  argmin pairwise_corr (most differentiated): "
          f"L={int(df.loc[df.pairwise_corr_mean.idxmin(), 'layer'])} "
          f"(corr={df.pairwise_corr_mean.min():.3f})")
    print(f"  argmax pairwise_corr (most register-like):  "
          f"L={int(df.loc[df.pairwise_corr_mean.idxmax(), 'layer'])} "
          f"(corr={df.pairwise_corr_mean.max():.3f})")

    # JSON
    top_patches = aggregate_top_patches(per_image_records, num_layers)
    out_json = {
        "variant": variant,
        "split": split,
        "n_validation_samples": len(per_image_records),
        "n_layers": num_layers,
        "stoplist_size": len(STOPLIST),
        "top_patches_k_per_word": TOP_PATCHES_K,
        "patches_kept_per_layer": TOP_PATCHES_KEEP,
        "per_layer": top_patches,
    }
    json_path = os.path.join(analysis_variant_root, "top_patches_per_layer.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"  → wrote {json_path}")

    # Quick sanity print: most-concentrated and least-concentrated layers
    concs = [(L, top_patches[str(L)]["concentration_topk"]) for L in range(num_layers)]
    concs.sort(key=lambda x: x[1])
    print(f"  Layer concentration (fraction of all top-{TOP_PATCHES_K} entries "
          f"covered by top-{TOP_PATCHES_KEEP} patches):")
    print(f"    Most spread-out (lowest concentration): L={concs[0][0]} ({concs[0][1]:.3f})")
    print(f"    Most concentrated (potential register): L={concs[-1][0]} ({concs[-1][1]:.3f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["qlora", "qdora", "lora", "dora"])
    p.add_argument("--also", default=None, choices=["qlora", "qdora", "lora", "dora"],
                   help="Optional second variant — runs diagnostics on both.")
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"],
                   help="Used to namespace default captures_root/analysis_root.")
    p.add_argument("--captures_root", default=None,
                   help="Default: results/explainability/{model_size}/captures")
    p.add_argument("--analysis_root", default=None,
                   help="Default: results/explainability/{model_size}/analysis")
    p.add_argument("--split", default="validation")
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
