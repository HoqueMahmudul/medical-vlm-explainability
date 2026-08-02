"""
Caption Generation Script for ImageCLEFmed Caption 2026
========================================================
Loads a fine-tuned LLaVA-OneVision model (base + PEFT adapter) and generates
captions for all images in a given split (validation or test).

Outputs a CSV file in the exact ImageCLEF submission format:
    "ID","Caption"

Usage:
    # Generate captions on validation set (for internal evaluation)
    python generate_captions.py \
        --model_size 0.5b \
        --adapter_path /projects/bfxe/mhoque/imageclefmed2026/checkpoints/llava-ov-0.5b_lora/best_adapter \
        --dataset_dir /work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/dev_caption \
        --split valid

    # Generate captions on test set (for competition submission)
    python generate_captions.py \
        --model_size 0.5b \
        --adapter_path /projects/bfxe/mhoque/imageclefmed2026/checkpoints/llava-ov-0.5b_lora/best_adapter \
        --dataset_dir /path/to/test_data \
        --split test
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
    parser = argparse.ArgumentParser(description="Generate captions using fine-tuned LLaVA-OneVision")

    parser.add_argument(
        "--model_size", type=str, required=True, choices=["0.5b", "7b", "72b"],
    )
    parser.add_argument(
        "--adapter_path", type=str, required=True,
        help="Path to the best_adapter directory from training",
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to dataset folder containing images/ and captions.csv",
    )
    parser.add_argument(
        "--split", type=str, default="valid", choices=["train", "valid", "test"],
        help="Which split to generate captions for",
    )
    parser.add_argument(
        "--peft_method", type=str, default="lora", choices=["lora", "qlora", "dora", "qdora"],
        help="PEFT method used during training (needed to load quantized models correctly)",
    )
    parser.add_argument(
        "--output_path", type=str, default=None,
        help="Where to save the output CSV. Defaults to output_dir/submission_{split}.csv",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256,
        help="Maximum number of tokens to generate per caption",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for generation (1 is safest for variable image sizes)",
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


def generate_captions(model, processor, image_ids, image_dir, max_new_tokens=256, device="cuda"):
    """
    Generate captions for a list of image IDs.

    Processes one image at a time (batch_size=1) because:
    - Images can have different sizes/aspect ratios
    - Avoids padding complications during generation
    - Memory-safe for large models
    """
    captions = []

    for image_id in tqdm(image_ids, desc="Generating captions"):
        image_path = os.path.join(image_dir, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")

        # Build the conversation — user prompt only, no assistant response
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": CAPTION_PROMPT},
                ],
            },
        ]

        # add_generation_prompt=True adds the assistant's turn start token
        # so the model knows it should start generating
        text = processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        inputs = processor(
            text=text, images=image, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # Greedy decoding for reproducibility
            )

        # Decode only the generated tokens (skip the input prompt tokens)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        caption = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        captions.append(caption)

    return captions


def main():
    args = parse_args()

    # Load model
    model, processor = load_model_and_processor(
        args.model_size, args.adapter_path, args.peft_method
    )

    # Read the CSV to get image IDs for the requested split
    csv_path = os.path.join(args.dataset_dir, "captions.csv")
    image_dir = os.path.join(args.dataset_dir, "images")

    df = pd.read_csv(csv_path)

    # Filter by split
    if args.split == "valid":
        df_split = df[df["ID"].str.contains("_valid_")]
    elif args.split == "train":
        df_split = df[df["ID"].str.contains("_train_")]
    else:
        # For test set, all IDs are included (no train/valid prefix filtering)
        df_split = df

    image_ids = df_split["ID"].tolist()
    print(f"Generating captions for {len(image_ids)} {args.split} images...")

    # Generate
    start_time = time.time()
    captions = generate_captions(
        model, processor, image_ids, image_dir,
        max_new_tokens=args.max_new_tokens,
    )
    elapsed = time.time() - start_time
    print(f"Generation completed in {elapsed / 60:.1f} minutes ({elapsed / len(image_ids):.2f}s per image)")

    # Save as CSV in ImageCLEF submission format
    output_df = pd.DataFrame({"ID": image_ids, "Caption": captions})

    if args.output_path:
        output_path = args.output_path
    else:
        output_path = os.path.join(
            os.path.dirname(args.adapter_path),
            f"submission_{args.split}.csv",
        )

    output_df.to_csv(output_path, index=False)
    print(f"Saved {len(output_df)} captions to: {output_path}")
    print(f"Format: {output_df.columns.tolist()}")
    print(f"\nFirst 3 generated captions:")
    for _, row in output_df.head(3).iterrows():
        print(f"  {row['ID']}: {row['Caption'][:100]}...")


if __name__ == "__main__":
    main()
