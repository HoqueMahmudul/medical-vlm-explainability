"""
Attention-Based Explainability for LLaVA-OneVision Medical Image Captioning
============================================================================
Per-image NPZ capture script. Loads a fine-tuned LLaVA-OneVision adapter,
runs greedy generation with attention + hidden-state extraction, then saves
per-image NPZ files for downstream layer-entropy analysis (Step 2) and
heatmap/bbox visualization (Step 3).

This is the Step 1 capture script per the ImageCLEF explainability plan.
See EXPLAINABILITY_STRATEGY.md (canonical) and the planning PDF for the
full pipeline; this file implements Sub-tasks 1.1.a, 1.1.b, 1.1.c, and 1.2.

USAGE
    python attention_explainability.py \\
        --variant qlora \\
        --model_size 0.5b \\
        --num_samples 10 \\
        --split validation

    # for the official 8-image CLEF submission set:
    python attention_explainability.py \\
        --variant qlora \\
        --model_size 0.5b \\
        --split clef

PROMPT — verified from scripts/data_pipeline.py line 23: "Describe this medical image."
This is the actual prompt used in the QLoRA and QDoRA fine-tunes; do not change.

OUTPUT LAYOUT
    captures/{variant}/{split}/sample_{i}/
        attention.npz             — see Sub-task 1.1.c spec below
        per_word_heatmaps.npz     — populated later by Step 3
    captures/{variant}/{split}/manifest.csv
    captures/{variant}/module_paths.txt
    captures/{variant}/dependency_versions.json
    captures/{variant}/resolved_token_ids.json
"""

import argparse
import csv
import json
import os
import random
import sys
import time
import traceback

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from peft import PeftModel
from scipy.ndimage import find_objects, gaussian_filter, label
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaOnevisionForConditionalGeneration,
)

from data_pipeline import CAPTION_PROMPT

MODEL_REGISTRY = {
    "0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    "7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "72b": "llava-hf/llava-onevision-qwen2-72b-ov-hf",
}

BASE_CROP_TOKENS = 729  # 27x27 for 384x384 base crop. Architecture-fixed for SigLIP-SO400M @ patch-14.
BASE_CROP_GRID = 27

# Hidden-state layer fractional positions, resolved at runtime to integer indices
# per the actual model's decoder layer count. For 0.5B (24 layers) this is roughly
# [1, 6, 12, 18, 23]; for 7B (28 layers) and 72B (80 layers) it scales automatically.
HIDDEN_STATE_FRACTIONS = [0.04, 0.25, 0.50, 0.75, 1.00]


# ---------------------------------------------------------------------------
# Sub-task 1.1.a: Module-path probe
# ---------------------------------------------------------------------------
def probe_module_paths(model, output_dir):
    """Enumerate model.named_modules() and log paths matching *lm_head and *.norm.

    Required input to Task 5.2 (logit lens) — PEFT wrapping prefixes module
    paths and we cannot assume the legacy `model.language_model.lm_head` path.
    """
    lines = ["--- Module paths ---"]
    for name, _ in model.named_modules():
        if name.endswith("lm_head") or name.endswith(".norm"):
            lines.append(name)
    lines.append("--- End module paths ---")

    out = os.path.join(output_dir, "module_paths.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"  → wrote {out}")
    return out


# ---------------------------------------------------------------------------
# Sub-task 1.1.b: Image-token-ID resolution + EOS resolution
# ---------------------------------------------------------------------------
def resolve_special_token_ids(model, processor, output_dir):
    """Resolve image_token_index from model config and EOS from tokenizer.
    Hardcoding 151646 / 151645 would silently mis-locate the visual range
    on any future variant; reading from config is the only safe path.
    """
    image_token_id = model.config.image_token_index
    eos_token_id = processor.tokenizer.eos_token_id
    info = {
        "image_token_id": int(image_token_id),
        "eos_token_id": int(eos_token_id),
        "source_image": "model.config.image_token_index",
        "source_eos": "processor.tokenizer.eos_token_id",
    }
    out = os.path.join(output_dir, "resolved_token_ids.json")
    with open(out, "w") as f:
        json.dump(info, f, indent=2)
    print(f"Resolved token IDs: image_token_id={image_token_id}, eos_token_id={eos_token_id}")
    print(f"  → wrote {out}")
    return image_token_id, eos_token_id


def log_dependency_versions(output_dir):
    """Per-Variant Verification Gate #6: pin and log dependency versions."""
    import importlib

    def _ver(modname):
        try:
            return importlib.import_module(modname).__version__
        except Exception:
            return "unknown"

    versions = {
        "transformers": _ver("transformers"),
        "peft": _ver("peft"),
        "bitsandbytes": _ver("bitsandbytes"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "python": sys.version.split()[0],
    }
    out = os.path.join(output_dir, "dependency_versions.json")
    with open(out, "w") as f:
        json.dump(versions, f, indent=2)
    print(f"Dependency versions logged: {versions}")
    print(f"  → wrote {out}")


def resolve_hidden_state_layers(num_layers):
    """Map fractional positions to integer indices into the hidden_states tuple.

    HuggingFace returns N+1 hidden states for an N-layer model: index 0 is the
    embedding output, indices 1 through N are post-residual outputs of decoder
    layers 0 through N-1. Index N is the truly final layer's output (input to
    final RMSNorm + lm_head). The fractional resolver therefore clamps to N,
    NOT N-1, so 1.00 resolves to the final layer.

    For 0.5B (24 layers): [1, 6, 12, 18, 24]
    For 7B  (28 layers): [1, 7, 14, 21, 28]
    For 72B (80 layers): [3, 20, 40, 60, 80]
    """
    layers = []
    for frac in HIDDEN_STATE_FRACTIONS:
        idx = max(0, min(num_layers, int(round(frac * num_layers))))
        if idx not in layers:
            layers.append(idx)
    return layers


# ---------------------------------------------------------------------------
# Word grouping (carries through to caption_words list-of-dicts per PDF spec)
# ---------------------------------------------------------------------------
def group_tokens_into_words(token_ids, tokenizer):
    """Group sub-tokens into whole words using whitespace boundaries.

    Returns list of dicts [{word: str, token_indices: [int, ...]}, ...]
    matching the NPZ caption_words spec from Sub-task 1.1.c.
    """
    words_struct = []
    current_word, current_indices = "", []
    for t, tid in enumerate(token_ids):
        token_text = tokenizer.decode([tid])
        if (token_text.startswith(" ") or t == 0) and current_word:
            words_struct.append({
                "word": current_word.strip(),
                "token_indices": current_indices,
            })
            current_word, current_indices = token_text, [t]
        else:
            current_word += token_text
            current_indices.append(t)
    if current_word.strip():
        words_struct.append({
            "word": current_word.strip(),
            "token_indices": current_indices,
        })
    return words_struct


# ---------------------------------------------------------------------------
# Heatmap upsampling, normalization, bbox extraction (PDF Tasks 3.1, 3.2)
# ---------------------------------------------------------------------------
def attention_to_heatmap(attn_vec, original_size):
    """Reshape 729-vector → 27×27 → bilinear upsample to (W, H) → min-max normalize."""
    assert attn_vec.shape[0] == BASE_CROP_TOKENS, (
        f"Expected {BASE_CROP_TOKENS} base-crop attention values, got {attn_vec.shape[0]}"
    )
    grid = attn_vec.reshape(BASE_CROP_GRID, BASE_CROP_GRID).astype(np.float32)
    W, H = original_size
    upsampled = cv2.resize(grid, (W, H), interpolation=cv2.INTER_LINEAR)
    m = float(upsampled.max())
    n = float(upsampled.min())
    if m > n:
        upsampled = (upsampled - n) / (m - n)
    else:
        upsampled = np.zeros_like(upsampled)
    return upsampled


def heatmap_to_bbox(heatmap, min_area_frac=0.01, smoothing_sigma=8.0):
    """PDF Task 3.2: Otsu threshold + connected components + most-attended-component.

    Note: PDF spec calls for skimage.filters.threshold_otsu, but skimage is
    not in the env. cv2.THRESH_OTSU is functionally equivalent (same algorithm,
    same Otsu's-method result) and cv2 is already a dependency.

    σ=8 GAUSSIAN SMOOTHING (added 2026-04-26): when the heatmap has small
    sharp scattered peaks (e.g. a genuine grounding layer that produces
    sub-1%-area connected components), Otsu + connected-components alone
    filters them all out → bbox=None even when the underlying attention is
    meaningful. Pre-smoothing with σ=8 px (at upsampled resolution) merges
    nearby peaks into larger components that pass the area threshold without
    losing localization. Smoothing applied INSIDE this function only — the
    raw heatmap shown in visualizations is unchanged.

    Returns (x_min, y_min, x_max, y_max) or None if no significant region.
    """
    smoothed = gaussian_filter(heatmap.astype(np.float32), sigma=smoothing_sigma)
    m = float(smoothed.max())
    if m <= 0:
        return None
    h8 = (smoothed * 255 / m).astype(np.uint8)
    _, mask = cv2.threshold(h8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask.sum() == 0:
        return None
    labeled, n = label(mask)
    if n == 0:
        return None
    min_area = min_area_frac * heatmap.size
    candidates = []
    for cid in range(1, n + 1):
        comp_mask = labeled == cid
        area = int(comp_mask.sum())
        if area < min_area:
            continue
        mean_val = float(heatmap[comp_mask].mean())
        candidates.append((cid, area, mean_val))
    if not candidates:
        return None
    winner = max(candidates, key=lambda x: x[2])  # highest mean heatmap value
    # SCIPY ≥1.17 COMPATIBILITY: find_objects requires an integer-labeled array,
    # not a boolean mask. Earlier scipy accepted `find_objects(labeled == winning_id)`,
    # but ≥1.17 raises TypeError. Pass the integer label array and index by (label-1).
    # See environment.yml: scipy>=1.17 is pinned for this reason.
    all_slices = find_objects(labeled)
    y_slice, x_slice = all_slices[winner[0] - 1]
    return (int(x_slice.start), int(y_slice.start), int(x_slice.stop), int(y_slice.stop))


# ---------------------------------------------------------------------------
# Per-sample processing
# ---------------------------------------------------------------------------
def process_one_sample(
    sample_idx, image_id, image_path, ground_truth, model, processor, output_dir,
    image_token_id, eos_token_id, hidden_state_layers, args, dtype_check=False,
):
    """Run inference + capture for one image. Saves per-image NPZ + appends to manifest."""
    image = Image.open(image_path).convert("RGB")

    conv = [{"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": CAPTION_PROMPT}]}]
    text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)

    # Phase 1: greedy generation (no attention requested here; cheaper)
    with torch.no_grad():
        gen_out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
        )
    generated_ids = gen_out.sequences  # (1, prompt_len + gen_len)
    prompt_len = inputs["input_ids"].shape[1]
    gen_tokens = generated_ids[0, prompt_len:].cpu().tolist()

    # Strip Qwen2 chat-template close marker (<|im_end|>), which is also EOS for
    # this model family. If porting to a non-Qwen base, this assumption needs revisiting.
    if gen_tokens and gen_tokens[-1] == eos_token_id:
        gen_tokens = gen_tokens[:-1]
    caption_text = processor.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    if not gen_tokens:
        print(f"[{sample_idx}] {image_id} — empty generation, skipping")
        return None

    # Phase 2: forward pass with attention + hidden states on full input+output
    full_len = prompt_len + len(gen_tokens)
    full_ids = generated_ids[:, :full_len]
    attention_mask = torch.ones_like(full_ids)

    fwd_kwargs = {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "pixel_values": inputs["pixel_values"],
        "output_attentions": True,
        "output_hidden_states": True,
        "return_dict": True,
        "use_cache": False,
    }
    if "image_sizes" in inputs:
        fwd_kwargs["image_sizes"] = inputs["image_sizes"]

    with torch.no_grad():
        fwd_out = model(**fwd_kwargs)

    attentions = fwd_out.attentions
    hidden_states = fwd_out.hidden_states
    num_layers = len(attentions)
    num_heads = attentions[0].shape[1]

    if dtype_check:
        print(f"  attention[0] dtype: {attentions[0].dtype}, "
              f"hidden_states[0] dtype: {hidden_states[0].dtype}")

    # Locate base-crop token range: first run of image_token_id (resolved from config)
    full_list = full_ids[0].cpu().tolist()
    img_positions = [i for i, t in enumerate(full_list) if t == image_token_id]
    if not img_positions:
        print(f"[{sample_idx}] {image_id} — no image tokens found, skipping")
        return None
    if len(img_positions) < BASE_CROP_TOKENS:
        print(f"[{sample_idx}] {image_id} — only {len(img_positions)} image tokens "
              f"(< {BASE_CROP_TOKENS}), skipping")
        return None
    vision_token_start = img_positions[0]
    vision_token_end = vision_token_start + BASE_CROP_TOKENS  # base crop slice [start:end]
    base_crop_indices = list(range(vision_token_start, vision_token_end))

    # Defensive assertion: pack_image_features (verified line 346 of installed
    # transformers 5.3.0) places base-crop tokens contiguously, base-first.
    # If a future transformers refactor changes that layout, this slice would
    # silently corrupt every downstream heatmap. Assert the contiguous-image-tokens
    # invariant explicitly so we fail loud rather than write wrong data.
    if not all(full_list[i] == image_token_id for i in base_crop_indices):
        non_image = [i for i in base_crop_indices if full_list[i] != image_token_id]
        raise AssertionError(
            f"Base-crop slice [{vision_token_start}:{vision_token_end}] contains "
            f"{len(non_image)} non-image tokens at positions {non_image[:5]}... "
            f"pack_image_features layout may have changed; re-verify against the "
            f"installed transformers source before trusting any heatmap."
        )
    gen_positions = list(range(prompt_len, full_len))
    num_gen = len(gen_tokens)

    # Build attention block per Sub-task 1.1.c spec:
    # Shape (num_layers, num_heads, num_caption_tokens, BASE_CROP_TOKENS), float16
    attn_block = np.zeros(
        (num_layers, num_heads, num_gen, BASE_CROP_TOKENS), dtype=np.float16
    )
    for L, layer_attn in enumerate(attentions):
        block = layer_attn[0, :, gen_positions, :][:, :, base_crop_indices]  # (H, num_gen, 729)
        attn_block[L] = block.float().cpu().numpy().astype(np.float16)

    # Hidden states stacked: (len(layers), num_caption_tokens, hidden_size), float16
    hs_layers = [L for L in hidden_state_layers if L < len(hidden_states)]
    hs_first = hidden_states[hs_layers[0]][0, gen_positions, :]
    hs_block = np.zeros(
        (len(hs_layers), num_gen, hs_first.shape[-1]), dtype=np.float16
    )
    for i, L in enumerate(hs_layers):
        hs_block[i] = hidden_states[L][0, gen_positions, :].float().cpu().numpy().astype(np.float16)

    # Caption words (list of dicts per PDF spec)
    words_struct = group_tokens_into_words(gen_tokens, processor.tokenizer)

    # Per-sample output dir
    sample_dir = os.path.join(output_dir, f"sample_{sample_idx}")
    os.makedirs(sample_dir, exist_ok=True)

    # NPZ contents per Sub-task 1.1.c spec.
    # NOTE on `vision_token_end`: this is `vision_token_start + 729`, i.e. the END
    # OF THE BASE-CROP SLICE we extract under Option C. It is NOT the end of all
    # image-token positions in input_ids — anyres images have additional
    # high-resolution tile + image_newline embedding positions after the base
    # crop. Those are intentionally excluded from the heatmap (see strategy doc §5,
    # §16). Slice `[vision_token_start : vision_token_end]` always yields exactly
    # 729 pure base-crop tokens (no newlines interleaved) per pack_image_features.
    np.savez_compressed(
        os.path.join(sample_dir, "attention.npz"),
        attention=attn_block,
        hidden_states=hs_block,
        hidden_state_layers=np.array(hs_layers, dtype=np.int32),
        caption_tokens=np.array(gen_tokens, dtype=np.int64),
        caption_text=caption_text,
        caption_words_json=json.dumps(words_struct),  # NPZ does not natively store dicts
        vision_token_start=np.int32(vision_token_start),
        vision_token_end=np.int32(vision_token_end),
        image_size=np.array([image.size[1], image.size[0]], dtype=np.int32),  # (H, W)
        image_path=image_path,
        image_id=image_id,
        ground_truth=ground_truth or "",
    )

    # Sanity check — attention sums on first row should be in (0, 1]
    if dtype_check:
        sample_sum = float(attn_block[0, 0, 0, :].astype(np.float32).sum())
        print(f"  attention[0,0,0,:].sum() = {sample_sum:.6f} "
              f"(expected in (0, 1]; visual-only slice, will be ≤ 1)")

    print(f"[{sample_idx}] {image_id}")
    print(f"  GT:  {ground_truth}")
    print(f"  GEN: {caption_text}")
    print(f"  saved: {sample_dir}/attention.npz "
          f"(attn={attn_block.shape}, hs={hs_block.shape}, words={len(words_struct)})")

    return {
        "image_id": image_id,
        "image_path": image_path,
        "modality": "",  # populated downstream if known
        "ground_truth_caption": ground_truth or "",
        "generated_caption": caption_text,
        "npz_path": os.path.join(sample_dir, "attention.npz"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["qlora", "qdora", "lora", "dora"],
                   help="PEFT variant — controls adapter path and output namespace.")
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"])
    p.add_argument("--num_samples", type=int, default=10,
                   help="For --split validation: number of random validation images.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--split", default="validation", choices=["validation", "clef"],
                   help="validation: random sample from dev_caption/_valid_; "
                        "clef: process all 8 ImageCLEF explainability submission images.")
    p.add_argument("--output_root",
                   default=None,
                   help="Root for variant-namespaced capture outputs. "
                        "Default: results/explainability/{model_size}/captures (model-size-namespaced).")
    args = p.parse_args()
    if args.output_root is None:
        args.output_root = (
            f"/projects/bfxe/mhoque/imageclefmed2026/results/explainability/"
            f"{args.model_size}/captures"
        )

    model_id = MODEL_REGISTRY[args.model_size]
    adapter_path = (
        f"/projects/bfxe/mhoque/imageclefmed2026/checkpoints/"
        f"llava-ov-{args.model_size}_{args.variant}/best_adapter"
    )
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"Adapter not found at {adapter_path}")

    # Variant-namespaced output dirs
    variant_root = os.path.join(args.output_root, args.variant)
    split_dir = os.path.join(variant_root, args.split)
    os.makedirs(split_dir, exist_ok=True)

    print(f"=== Variant: {args.variant} | Model: {args.model_size} | Split: {args.split} ===")
    print(f"Adapter: {adapter_path}")
    print(f"Output:  {split_dir}")

    # Per-Variant Verification Gate #6: log dependency versions
    log_dependency_versions(variant_root)

    # Load processor
    print(f"\nLoading processor: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"

    # Load model with eager attention (REQUIRED for output_attentions=True; sdpa returns None)
    print(f"Loading base model with attn_implementation='eager'")
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
        "device_map": "auto",
    }
    if args.variant in ("qlora", "qdora"):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(model_id, **model_kwargs)

    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    # Sub-task 1.1.a: module-path probe
    probe_module_paths(model, variant_root)

    # Sub-task 1.1.b: resolve token IDs from config (NOT hardcoded)
    image_token_id, eos_token_id = resolve_special_token_ids(model, processor, variant_root)

    # Resolve hidden-state layer indices for this model size from actual config
    num_decoder_layers = int(model.config.text_config.num_hidden_layers)
    hidden_state_layers = resolve_hidden_state_layers(num_decoder_layers)
    print(f"Decoder layers: {num_decoder_layers}; hidden_state_layers (resolved): {hidden_state_layers}")

    # Build sample list per split
    if args.split == "validation":
        dataset_dir = "/work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/dev_caption"
        df = pd.read_csv(os.path.join(dataset_dir, "captions.csv"))
        valid_df = df[df["ID"].str.contains("_valid_")].reset_index(drop=True)
        random.seed(args.seed)
        indices = random.sample(range(len(valid_df)), min(args.num_samples, len(valid_df)))
        samples = []
        for i, idx in enumerate(indices):
            row = valid_df.iloc[idx]
            samples.append({
                "image_id": row["ID"],
                "image_path": os.path.join(dataset_dir, "images", f"{row['ID']}.jpg"),
                "ground_truth": row["Caption"],
            })
    else:  # split == "clef"
        clef_dir = "/work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/explainability"
        files = sorted(f for f in os.listdir(clef_dir) if f.endswith(".jpg"))
        samples = []
        for fname in files:
            image_id = os.path.splitext(fname)[0]
            samples.append({
                "image_id": image_id,
                "image_path": os.path.join(clef_dir, fname),
                "ground_truth": "",  # no GT for CLEF set
            })

    # Log capture configuration for reproducibility (seed, num_samples, image_ids).
    # Same seed + same num_samples on same dataset reproduces the exact image set.
    capture_config = {
        "variant": args.variant,
        "model_size": args.model_size,
        "split": args.split,
        "num_samples_requested": args.num_samples,
        "num_samples_actual": len(samples),
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "image_ids": [s["image_id"] for s in samples],
    }
    with open(os.path.join(split_dir, "capture_config.json"), "w") as f:
        json.dump(capture_config, f, indent=2)

    print(f"\nProcessing {len(samples)} {args.split} images (seed={args.seed})")
    print(f"Output: {split_dir}\n")

    # MANIFEST INVARIANT: Resumable for new image_ids, idempotent for re-processed image_ids.
    # Do NOT refactor back to pure append — that breaks the idempotency half of the invariant
    # and silently leaves stale duplicate rows when a sanity-N run is followed by a larger-N
    # rerun (or any re-run that overlaps image_ids).
    #
    # Manifest CSV per Sub-task 1.1.c — opened in append mode and flushed per row
    # so a mid-loop crash or SLURM timeout still preserves a valid partial manifest
    # alongside the per-sample NPZs that did complete.
    #
    # Dedupe-on-open: if a previous run left rows for image_ids we are about to
    # re-process, the per-image NPZ at sample_{i}/ gets correctly OVERWRITTEN, but
    # appending here would leave a stale duplicate row. We read existing rows first,
    # rewrite the file with only rows whose image_ids we are NOT going to touch,
    # then re-open in append mode for the new rows.
    manifest_path = os.path.join(split_dir, "manifest.csv")
    manifest_fields = [
        "image_id", "image_path", "modality",
        "ground_truth_caption", "generated_caption", "npz_path",
    ]

    # RESUMABILITY (added 2026-04-28): skip samples whose NPZ already exists on disk.
    # Allows resuming a SLURM-timeout-killed run without redundant compute.
    # Determinism (greedy decoding + fixed seed + frozen weights) means re-processing
    # would produce bit-identical NPZs, so skipping is semantically equivalent.
    # On a fresh run (no NPZs on disk) samples_to_process == samples, so behavior
    # is unchanged from the original "process all" path.
    samples_to_process = []
    for i, sample in enumerate(samples):
        npz_path = os.path.join(split_dir, f"sample_{i}", "attention.npz")
        if os.path.exists(npz_path):
            continue
        samples_to_process.append((i, sample))
    n_skipped = len(samples) - len(samples_to_process)
    if n_skipped > 0:
        print(f"  Resume: {n_skipped} sample(s) already on disk → will skip; "
              f"processing {len(samples_to_process)} new sample(s).")

    new_run_image_ids = {s["image_id"] for _, s in samples_to_process}
    if os.path.exists(manifest_path) and os.path.getsize(manifest_path) > 0:
        try:
            existing_df = pd.read_csv(manifest_path)
            keep_df = existing_df[~existing_df["image_id"].isin(new_run_image_ids)]
            keep_df.to_csv(manifest_path, index=False)
            if len(keep_df) < len(existing_df):
                print(f"  Manifest dedupe: removed {len(existing_df) - len(keep_df)} stale "
                      f"row(s) for image_ids being re-processed in this run.")
        except Exception as e:
            print(f"  Manifest dedupe skipped (could not parse existing): {e}")

    write_header = not os.path.exists(manifest_path) or os.path.getsize(manifest_path) == 0
    manifest_f = open(manifest_path, "a", newline="")
    manifest_writer = csv.DictWriter(manifest_f, fieldnames=manifest_fields)
    if write_header:
        manifest_writer.writeheader()
        manifest_f.flush()

    # Per-Variant Verification Gate #4: dtype confirmation on first sample.
    # `first_proc_i` = the original sample index of the first sample we actually process
    # in THIS run. On a fresh run that's 0; on a resume it's the first un-captured index.
    # The dtype check still runs on the first ACTUAL processed sample so the gate fires
    # at least once per variant per run.
    completed_count = 0
    start_time = time.time()
    first_proc_i = samples_to_process[0][0] if samples_to_process else -1
    for i, sample in samples_to_process:
        try:
            row = process_one_sample(
                i, sample["image_id"], sample["image_path"], sample["ground_truth"],
                model, processor, split_dir,
                image_token_id, eos_token_id, hidden_state_layers, args,
                dtype_check=(i == first_proc_i),
            )
            if row:
                manifest_writer.writerow(row)
                manifest_f.flush()
                os.fsync(manifest_f.fileno())  # force OS flush so SLURM kill preserves the row
                completed_count += 1

                # Verify resolved image_token_id matches input_ids on first processed sample
                if i == first_proc_i:
                    print(f"  Verification: image_token_id={image_token_id} "
                          f"appeared in input_ids ✓")
        except Exception as e:
            print(f"[{i}] FAILED: {e}")
            traceback.print_exc()

    manifest_f.close()
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    if n_skipped > 0:
        total_on_disk = n_skipped + completed_count
        print(f"Done. {completed_count} new sample(s) captured this run "
              f"({n_skipped} pre-existing skipped); "
              f"{total_on_disk}/{len(samples)} total on disk in {elapsed:.1f}s")
    else:
        print(f"Done. {completed_count}/{len(samples)} samples captured in {elapsed:.1f}s")
    print(f"  per-sample NPZs: {split_dir}/sample_*/attention.npz")
    print(f"  manifest:        {manifest_path}")
    print(f"  module paths:    {variant_root}/module_paths.txt")
    print(f"  token IDs:       {variant_root}/resolved_token_ids.json")
    print(f"  dependencies:    {variant_root}/dependency_versions.json")


if __name__ == "__main__":
    main()
