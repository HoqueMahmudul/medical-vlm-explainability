"""
clef_capture.py — CLEF 8-image capture (separable from rendering).
==================================================================
Purpose-built for the ImageCLEF explainability submission set:
8 specific images at /work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/explainability/.

Differences from attention_explainability.py:
  - No --split arg (always CLEF)
  - No --num_samples / random sampling (always all 8 images)
  - Sample directories named sample_<image_id> (not sample_<index>) for clarity
    — the 8 image IDs are meaningful and there's no ambiguity
  - No ground-truth field in NPZ or manifest (CLEF set has none)
  - Same NPZ schema as validation captures otherwise
  - All 8 verification gates from EXPLAINABILITY_STRATEGY.md §18 apply

Capture phase only — rendering is a separate script (clef_render.py) that
reads the NPZs. This separation lets us re-render at different layer configs
or output formats without re-capturing.

USAGE
    python clef_capture.py --variant qlora
    python clef_capture.py --variant qdora

OUTPUT
    captures/{variant}/clef/
      module_paths.txt
      resolved_token_ids.json
      dependency_versions.json
      capture_config.json
      manifest.csv  (image_id, image_path, generated_caption, npz_path)
      sample_<image_id>/attention.npz
"""

import argparse
import csv
import importlib
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaOnevisionForConditionalGeneration

from data_pipeline import CAPTION_PROMPT

MODEL_REGISTRY = {
    "0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    "7b":   "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "72b":  "llava-hf/llava-onevision-qwen2-72b-ov-hf",
}

CLEF_IMAGE_DIR = "/work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/explainability"
BASE_CROP_TOKENS = 729
HIDDEN_STATE_FRACTIONS = [0.04, 0.25, 0.50, 0.75, 1.00]


def resolve_hidden_state_layers(num_layers):
    """Same fractional resolver as attention_explainability.py — clamps to N (not N-1)
    so 1.00 → final layer's hidden state output."""
    layers = []
    for frac in HIDDEN_STATE_FRACTIONS:
        idx = max(0, min(num_layers, int(round(frac * num_layers))))
        if idx not in layers:
            layers.append(idx)
    return layers


def probe_module_paths(model, output_dir):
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


def resolve_special_token_ids(model, processor, output_dir):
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
    def _ver(modname):
        try:
            return importlib.import_module(modname).__version__
        except Exception:
            return "unknown"
    versions = {
        "transformers": _ver("transformers"),
        "peft":         _ver("peft"),
        "bitsandbytes": _ver("bitsandbytes"),
        "torch":        torch.__version__,
        "cuda":         torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "python":       sys.version.split()[0],
        "gpu_name":     torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(no GPU)",
    }
    out = os.path.join(output_dir, "dependency_versions.json")
    with open(out, "w") as f:
        json.dump(versions, f, indent=2)
    print(f"Dependency versions logged: {versions}")
    print(f"  → wrote {out}")


def group_tokens_into_words(token_ids, tokenizer):
    """Same word-grouping logic as attention_explainability.py."""
    out = []
    current_word, current_indices = "", []
    for t, tid in enumerate(token_ids):
        token_text = tokenizer.decode([tid])
        if (token_text.startswith(" ") or t == 0) and current_word:
            out.append({"word": current_word.strip(), "token_indices": current_indices})
            current_word, current_indices = token_text, [t]
        else:
            current_word += token_text
            current_indices.append(t)
    if current_word.strip():
        out.append({"word": current_word.strip(), "token_indices": current_indices})
    return out


def process_one_clef_image(idx, image_id, image_path, model, processor,
                           output_dir, image_token_id, eos_token_id,
                           hidden_state_layers, args, dtype_check=False):
    """Mirrors attention_explainability.py:process_one_sample but no GT field
    and saves under sample_<image_id>/."""
    image = Image.open(image_path).convert("RGB")

    conv = [{"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": CAPTION_PROMPT}]}]
    text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)

    # Phase 1: greedy generation
    with torch.no_grad():
        gen_out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
        )
    generated_ids = gen_out.sequences
    prompt_len = inputs["input_ids"].shape[1]
    gen_tokens = generated_ids[0, prompt_len:].cpu().tolist()
    if gen_tokens and gen_tokens[-1] == eos_token_id:
        gen_tokens = gen_tokens[:-1]
    caption_text = processor.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    if not gen_tokens:
        print(f"[{idx}] {image_id} — empty generation, skipping")
        return None

    # Phase 2: forward with attention + hidden states
    full_len = prompt_len + len(gen_tokens)
    full_ids = generated_ids[:, :full_len]
    attention_mask = torch.ones_like(full_ids)
    fwd_kwargs = {
        "input_ids": full_ids, "attention_mask": attention_mask,
        "pixel_values": inputs["pixel_values"],
        "output_attentions": True, "output_hidden_states": True,
        "return_dict": True, "use_cache": False,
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

    full_list = full_ids[0].cpu().tolist()
    img_positions = [i for i, t in enumerate(full_list) if t == image_token_id]
    if not img_positions or len(img_positions) < BASE_CROP_TOKENS:
        print(f"[{idx}] {image_id} — insufficient image tokens, skipping")
        return None
    vision_token_start = img_positions[0]
    vision_token_end = vision_token_start + BASE_CROP_TOKENS
    base_crop_indices = list(range(vision_token_start, vision_token_end))
    if not all(full_list[i] == image_token_id for i in base_crop_indices):
        bad = [i for i in base_crop_indices if full_list[i] != image_token_id]
        raise AssertionError(
            f"Base-crop slice [{vision_token_start}:{vision_token_end}] contains "
            f"{len(bad)} non-image tokens at {bad[:5]}..."
        )

    gen_positions = list(range(prompt_len, full_len))
    num_gen = len(gen_tokens)

    # Attention block: (num_layers, num_heads, num_gen, 729) fp16
    attn_block = np.zeros((num_layers, num_heads, num_gen, BASE_CROP_TOKENS), dtype=np.float16)
    for L, layer_attn in enumerate(attentions):
        block = layer_attn[0, :, gen_positions, :][:, :, base_crop_indices]
        attn_block[L] = block.float().cpu().numpy().astype(np.float16)

    # Hidden states stacked: (n_hs_layers, num_gen, hidden_size) fp16
    hs_layers = [L for L in hidden_state_layers if L < len(hidden_states)]
    hs_first = hidden_states[hs_layers[0]][0, gen_positions, :]
    hs_block = np.zeros((len(hs_layers), num_gen, hs_first.shape[-1]), dtype=np.float16)
    for i, L in enumerate(hs_layers):
        hs_block[i] = hidden_states[L][0, gen_positions, :].float().cpu().numpy().astype(np.float16)

    words_struct = group_tokens_into_words(gen_tokens, processor.tokenizer)

    sample_dir = os.path.join(output_dir, f"sample_{image_id}")
    os.makedirs(sample_dir, exist_ok=True)

    # NPZ — note: NO ground_truth field (CLEF has no GT)
    np.savez_compressed(
        os.path.join(sample_dir, "attention.npz"),
        attention=attn_block,
        hidden_states=hs_block,
        hidden_state_layers=np.array(hs_layers, dtype=np.int32),
        caption_tokens=np.array(gen_tokens, dtype=np.int64),
        caption_text=caption_text,
        caption_words_json=json.dumps(words_struct),
        vision_token_start=np.int32(vision_token_start),
        vision_token_end=np.int32(vision_token_end),
        image_size=np.array([image.size[1], image.size[0]], dtype=np.int32),
        image_path=image_path,
        image_id=image_id,
    )

    print(f"[{idx}] {image_id}")
    print(f"  GEN: {caption_text}")
    print(f"  saved: {sample_dir}/attention.npz "
          f"(attn={attn_block.shape}, hs={hs_block.shape}, words={len(words_struct)})")

    return {
        "image_id": image_id,
        "image_path": image_path,
        "generated_caption": caption_text,
        "npz_path": os.path.join(sample_dir, "attention.npz"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["qlora", "qdora", "lora", "dora"])
    p.add_argument("--model_size", default="0.5b", choices=["0.5b", "7b", "72b"])
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--output_root",
                   default=None,
                   help="Default: results/explainability/{model_size}/captures (model-size-namespaced).")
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

    output_dir = os.path.join(args.output_root, args.variant, "clef")
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== CLEF capture — variant: {args.variant} | model: {args.model_size} ===")
    print(f"Adapter: {adapter_path}")
    print(f"Output:  {output_dir}\n")

    log_dependency_versions(output_dir)

    print(f"Loading processor: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"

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

    # Per-Variant Verification Gates §18
    probe_module_paths(model, output_dir)
    image_token_id, eos_token_id = resolve_special_token_ids(model, processor, output_dir)

    num_decoder_layers = int(model.config.text_config.num_hidden_layers)
    hidden_state_layers = resolve_hidden_state_layers(num_decoder_layers)
    print(f"Decoder layers: {num_decoder_layers}; hidden_state_layers: {hidden_state_layers}")

    # Enumerate the 8 CLEF images (sorted for determinism)
    files = sorted(f for f in os.listdir(CLEF_IMAGE_DIR) if f.endswith(".jpg"))
    samples = []
    for fname in files:
        image_id = os.path.splitext(fname)[0]
        samples.append({
            "image_id": image_id,
            "image_path": os.path.join(CLEF_IMAGE_DIR, fname),
        })

    capture_config = {
        "variant": args.variant,
        "model_size": args.model_size,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "split": "clef",
        "n_images": len(samples),
        "max_new_tokens": args.max_new_tokens,
        "image_ids": [s["image_id"] for s in samples],
        "clef_image_dir": CLEF_IMAGE_DIR,
        "timestamp_unix": int(time.time()),
    }
    with open(os.path.join(output_dir, "capture_config.json"), "w") as f:
        json.dump(capture_config, f, indent=2)

    print(f"\nProcessing {len(samples)} CLEF images")
    print(f"Output: {output_dir}\n")

    # Manifest CSV — same dedupe-on-open invariant as validation captures
    manifest_path = os.path.join(output_dir, "manifest.csv")
    fields = ["image_id", "image_path", "generated_caption", "npz_path"]
    new_run_image_ids = {s["image_id"] for s in samples}
    if os.path.exists(manifest_path) and os.path.getsize(manifest_path) > 0:
        try:
            import pandas as pd
            existing = pd.read_csv(manifest_path)
            keep = existing[~existing["image_id"].isin(new_run_image_ids)]
            keep.to_csv(manifest_path, index=False)
            if len(keep) < len(existing):
                print(f"  Manifest dedupe: removed {len(existing)-len(keep)} stale row(s)")
        except Exception as e:
            print(f"  Manifest dedupe skipped: {e}")
    write_header = not os.path.exists(manifest_path) or os.path.getsize(manifest_path) == 0
    mf = open(manifest_path, "a", newline="")
    mw = csv.DictWriter(mf, fieldnames=fields)
    if write_header:
        mw.writeheader(); mf.flush()

    completed = 0
    start = time.time()
    for i, sample in enumerate(samples):
        try:
            row = process_one_clef_image(
                i, sample["image_id"], sample["image_path"],
                model, processor, output_dir,
                image_token_id, eos_token_id, hidden_state_layers, args,
                dtype_check=(i == 0),
            )
            if row:
                mw.writerow(row); mf.flush(); os.fsync(mf.fileno())
                completed += 1
                if i == 0:
                    print(f"  Verification: image_token_id={image_token_id} present in input_ids ✓")
        except Exception as e:
            print(f"[{i}] {sample['image_id']} FAILED: {e}")
            traceback.print_exc()

    mf.close()
    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"Done. {completed}/{len(samples)} CLEF images captured in {elapsed:.1f}s")
    print(f"  manifest:        {manifest_path}")
    print(f"  per-sample NPZs: {output_dir}/sample_*/attention.npz")
    print(f"  module paths:    {output_dir}/module_paths.txt")
    print(f"  token IDs:       {output_dir}/resolved_token_ids.json")
    print(f"  dependencies:    {output_dir}/dependency_versions.json")
    print(f"  capture config:  {output_dir}/capture_config.json")


if __name__ == "__main__":
    main()
