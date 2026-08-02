"""
Test-Set Caption Generation for ImageCLEFmed Caption 2026
==========================================================
Loads a fine-tuned LLaVA-OneVision model (base + PEFT adapter) and generates
captions for all images in a test-set directory.

Unlike the validation-oriented `generate_captions.py`, this script:
- Enumerates images directly from the directory (no captions.csv required)
- Writes results incrementally (row-by-row) so partial progress is preserved
- Auto-resumes from an existing CSV if present (skips already-processed IDs)

Output CSV format (ImageCLEF submission format):
    ID,Caption

Usage:
    python test_generate_captions.py \
        --model_size 7b \
        --peft_method qlora \
        --adapter_path /projects/.../checkpoints/llava-ov-7b_qlora/best_adapter \
        --dataset_dir /work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/test_caption_images \
        --output_path /projects/.../results/llava-ov-7b_qlora/submission_test.csv
"""

import argparse
import os
import time

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

from data_pipeline import CAPTION_PROMPT


MODEL_REGISTRY = {
    "0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    "7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "72b": "llava-hf/llava-onevision-qwen2-72b-ov-hf",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate test-set captions using fine-tuned LLaVA-OneVision")

    parser.add_argument(
        "--model_size", type=str, required=True, choices=["0.5b", "7b", "72b"],
    )
    parser.add_argument(
        "--adapter_path", type=str, required=True,
        help="Path to the best_adapter directory from training",
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to test dataset folder (must contain images/ subdirectory)",
    )
    parser.add_argument(
        "--peft_method", type=str, default="lora", choices=["lora", "qlora", "dora", "qdora"],
        help="PEFT method used during training (needed to load quantized models correctly)",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Where to save the output CSV (resumes from it if it already exists)",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256,
        help="Maximum number of tokens to generate per caption",
    )
    parser.add_argument(
        "--max_images", type=int, default=None,
        help="Optional: process only the first N remaining images (for sanity testing). Default: all.",
    )

    return parser.parse_args()


def load_model_and_processor(model_size, adapter_path, peft_method):
    """
    Load the base model, apply the fine-tuned adapter, and return both.

    For QLoRA/QDoRA adapters, the base model must be loaded in 4-bit
    (same quantization as during training) before applying the adapter.
    """
    model_id = MODEL_REGISTRY[model_size]
    print(f"Loading base model: {model_id}")

    # Set up quantization if the adapter was trained with QLoRA/QDoRA
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }

    if peft_method in ("qlora", "qdora"):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        # Auto-shard 4-bit weights across all visible GPUs. Required for 72B
        # on A100-40GB (model alone is ~36 GB, exceeds single-GPU VRAM); safe
        # for 0.5B/7B too — they just stay on cuda:0 when one GPU is visible.
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = "auto"

    base_model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_id, **model_kwargs
    )

    # Load the fine-tuned adapter on top of the base model
    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    # Load processor from the adapter directory (it was saved there during training)
    processor = AutoProcessor.from_pretrained(adapter_path)
    processor.tokenizer.padding_side = "left"  # Left padding for generation

    return model, processor


def main():
    args = parse_args()

    # Enumerate all test images from the directory (no CSV required)
    image_dir = os.path.join(args.dataset_dir, "images")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    image_files = sorted(f for f in os.listdir(image_dir) if f.endswith(".jpg"))
    all_image_ids = [os.path.splitext(f)[0] for f in image_files]
    print(f"Found {len(all_image_ids)} test images in {image_dir}")

    # Resume from existing CSV if present — skip already-processed IDs
    processed_ids = set()
    if os.path.exists(args.output_path):
        existing_df = pd.read_csv(args.output_path)
        processed_ids = set(existing_df["ID"].tolist())
        print(f"Resuming from existing CSV: {len(processed_ids)} captions already written")
    else:
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        # Initialize CSV with header for fresh runs
        pd.DataFrame(columns=["ID", "Caption"]).to_csv(args.output_path, index=False)
        print(f"Starting fresh — wrote header to {args.output_path}")

    image_ids = [i for i in all_image_ids if i not in processed_ids]
    print(f"Remaining to generate: {len(image_ids)}")

    if args.max_images is not None:
        image_ids = image_ids[:args.max_images]
        print(f"--max_images set: limiting this run to {len(image_ids)} images")

    if not image_ids:
        print("All images already processed. Exiting.")
        return

    # Load model only if there's work to do
    model, processor = load_model_and_processor(
        args.model_size, args.adapter_path, args.peft_method
    )
    device = model.device

    # Generate + append per-row (CSV persists after every image → zero data loss on interrupt)
    start_time = time.time()

    for image_id in tqdm(image_ids, desc="Generating captions"):
        image_path = os.path.join(image_dir, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")

        # Same conversation format as training (user turn only, model generates assistant response)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": CAPTION_PROMPT},
                ],
            },
        ]

        # add_generation_prompt=True adds the assistant turn start token
        text = processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        inputs = processor(
            text=text, images=image, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,  # Greedy decoding for reproducibility
            )

        # Decode only the generated tokens (skip the input prompt tokens)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        caption = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Append single row to CSV — flush to disk before next iteration
        pd.DataFrame([{"ID": image_id, "Caption": caption}]).to_csv(
            args.output_path, mode="a", header=False, index=False
        )

    elapsed = time.time() - start_time
    per_image = elapsed / max(len(image_ids), 1)
    print(f"\nGeneration completed in {elapsed / 60:.1f} minutes ({per_image:.2f}s per image)")
    print(f"Saved {len(image_ids)} new captions to: {args.output_path}")

    # Show a few examples
    final_df = pd.read_csv(args.output_path)
    print(f"Total captions in file: {len(final_df)}")
    print(f"\nFirst 3 generated captions:")
    for _, row in final_df.head(3).iterrows():
        print(f"  {row['ID']}: {str(row['Caption'])[:100]}")


if __name__ == "__main__":
    main()
