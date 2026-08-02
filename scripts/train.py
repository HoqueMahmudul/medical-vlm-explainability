"""
Training Script for LLaVA-OneVision Medical Image Captioning
=============================================================
Fine-tunes LLaVA-OneVision (0.5B / 7B / 72B) using PEFT methods
(LoRA / QLoRA / DoRA / QDoRA) on the ImageCLEFmed Caption 2026 dataset.

Usage:
    python train.py --model_size 0.5b --peft_method lora
    python train.py --model_size 7b --peft_method qlora
    python train.py --model_size 72b --peft_method qdora

All 12 combinations (3 sizes x 4 methods) use the same script.
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import torch
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaOnevisionForConditionalGeneration,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import wandb

from data_pipeline import get_datasets


# ============================================================
# 1. MODEL REGISTRY
# Maps model_size argument to HuggingFace model ID.
# All three share the same architecture (SigLIP + MLP + Qwen2),
# only the LLM decoder size differs.
# ============================================================
MODEL_REGISTRY = {
    "0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    "7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "72b": "llava-hf/llava-onevision-qwen2-72b-ov-hf",
}

# Learning rate per model size (smaller models can tolerate higher LR)
LR_REGISTRY = {
    "0.5b": 2e-4,
    "7b": 1e-4,
    "72b": 1e-4,
}


# ============================================================
# 2. ARGUMENT PARSER
# These are the only two things that change between runs.
# Everything else (rank, alpha, batch size, etc.) is fixed
# for a controlled experiment.
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune LLaVA-OneVision for medical image captioning")

    parser.add_argument(
        "--model_size",
        type=str,
        required=True,
        choices=["0.5b", "7b", "72b"],
        help="Model size: 0.5b, 7b, or 72b",
    )
    parser.add_argument(
        "--peft_method",
        type=str,
        required=True,
        choices=["lora", "qlora", "dora", "qdora"],
        help="PEFT method: lora, qlora, dora, or qdora",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="/work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/dev_caption",
        help="Path to the dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/projects/bfxe/mhoque/imageclefmed2026/checkpoints",
        help="Base directory for saving checkpoints",
    )
    parser.add_argument(
        "--target_modules",
        type=str,
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj", "linear_1", "linear_2"],
        help="Which modules to apply LoRA to (decoder + multimodal projector)",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Resume training. Pass 'auto' to load the latest checkpoint in output_dir, "
             "or pass a specific checkpoint path. Omit to train from scratch. "
             "Restores model weights, optimizer state, LR scheduler, RNG, global_step.",
    )

    return parser.parse_args()


# ============================================================
# 3. QUANTIZATION CONFIG
# Only used for QLoRA and QDoRA.
# NF4 (Normal Float 4-bit) compresses the frozen base model
# weights to 4 bits, reducing memory by ~4x.
# Double quantization further compresses the quantization
# constants themselves.
# ============================================================
def get_quantization_config(peft_method):
    """Returns BitsAndBytesConfig for quantized methods, None otherwise."""
    if peft_method in ("qlora", "qdora"):
        return BitsAndBytesConfig(
            load_in_4bit=True,                    # Compress weights to 4-bit
            bnb_4bit_quant_type="nf4",            # NF4 format (optimal for normally-distributed weights)
            bnb_4bit_compute_dtype=torch.bfloat16, # Compute in bf16 for speed
            bnb_4bit_use_double_quant=True,        # Quantize the quantization constants too
        )
    return None


# ============================================================
# 4. PEFT (LoRA/DoRA) CONFIG
# Controls which parts of the model get trained.
# - r=16: rank of the low-rank matrices (higher = more capacity but more params)
# - lora_alpha=32: scaling factor (usually 2x rank)
# - use_dora: enables magnitude-direction decomposition (DoRA/QDoRA)
# ============================================================
def get_peft_config(peft_method, target_modules):
    """Returns LoraConfig with use_dora flag set based on method."""
    use_dora = peft_method in ("dora", "qdora")

    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target_modules,
        use_dora=use_dora,
        task_type="CAUSAL_LM",
    )


# ============================================================
# 5. DATA COLLATOR
# The Trainer calls this to combine individual samples into a batch.
# It uses the processor to:
#   - Resize and normalize images
#   - Tokenize the conversation text
#   - Create attention masks
#   - Set up labels (only the assistant's response is trained on)
# ============================================================
class LlavaCaptionCollator:
    """
    Collates individual samples into batches for training.

    Why a custom collator?
    - LLaVA needs both image pixels AND tokenized text
    - The processor handles image preprocessing + tokenization together
    - We need to mask the user prompt in labels (only train on caption generation)
    """

    def __init__(self, processor):
        self.processor = processor
        # Token IDs for finding where the assistant response starts
        # Qwen2 chat template: <|im_start|>assistant\n{caption}<|im_end|>
        self.im_start_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.assistant_id = processor.tokenizer.encode("assistant", add_special_tokens=False)[0]

    def __call__(self, batch):
        """
        Args:
            batch: list of dicts from MedCaptionDataset.__getitem__
                   each has 'image' (PIL) and 'conversation' (list of dicts)

        Returns:
            dict with 'input_ids', 'attention_mask', 'pixel_values', 'labels'
        """
        images = [sample["image"] for sample in batch]
        conversations = [sample["conversation"] for sample in batch]

        # apply_chat_template converts conversations to token IDs
        # It handles the special tokens, image placeholders, etc.
        texts = [
            self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            for conv in conversations
        ]

        # Process images + text together
        processed = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        # Create labels — mask everything EXCEPT the assistant's caption
        # Token sequence looks like:
        #   <|im_start|>user <image>\n{prompt}<|im_end|><|im_start|>assistant\n{caption}<|im_end|>
        #   [------------ MASK (all -100) ------------][-- keep for training --]
        labels = processed["input_ids"].clone()

        for i, input_ids in enumerate(labels):
            # Find <|im_start|> followed by "assistant" — marks start of assistant turn
            mask_end = 0
            for j in range(len(input_ids) - 1):
                if input_ids[j] == self.im_start_id and input_ids[j + 1] == self.assistant_id:
                    # Mask everything up to and including the newline after "assistant"
                    # <|im_start|>(j) assistant(j+1) \n(j+2) caption_starts(j+3)
                    mask_end = j + 3
                    break

            # Mask the user prompt (everything before the caption)
            labels[i, :mask_end] = -100

            # Also mask padding tokens
            labels[i, input_ids == self.processor.tokenizer.pad_token_id] = -100

        processed["labels"] = labels

        return processed


# ============================================================
# 6. EFFICIENCY METRICS LOGGING
# Collected at zero extra cost — just reading counters.
# These help compare the practical cost of each PEFT method.
#
# Metrics collected:
#   BEFORE training: trainable param count, % trainable, total params
#   EACH epoch:      training time per epoch, peak GPU memory
#   END of training: epochs to convergence, adapter checkpoint size
#   AFTER training:  inference latency (500 val images), inference GPU memory
# ============================================================
def log_model_metrics(model, output_dir):
    """Log parameter counts and save model architecture. Called before training."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total = trainable + frozen
    pct = trainable / total * 100

    metrics = {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": frozen,
        "trainable_pct": round(pct, 4),
    }
    print(f"Total:     {total:,}")
    print(f"Trainable: {trainable:,} ({pct:.4f}%)")
    print(f"Frozen:    {frozen:,}")

    # Save full model architecture to a text file
    arch_path = os.path.join(output_dir, "model_architecture.txt")
    with open(arch_path, "w") as f:
        f.write(str(model))
        f.write("\n\n" + "=" * 60 + "\n")
        f.write("PARAMETER SUMMARY\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total parameters:     {total:,}\n")
        f.write(f"Trainable parameters: {trainable:,} ({pct:.4f}%)\n")
        f.write(f"Frozen parameters:    {frozen:,}\n")
        f.write("\n" + "=" * 60 + "\n")
        f.write("TRAINABLE MODULES\n")
        f.write("=" * 60 + "\n")
        for name, param in model.named_parameters():
            if param.requires_grad:
                f.write(f"  {name}: {param.shape} ({param.numel():,} params)\n")
    print(f"Model architecture saved to: {arch_path}")

    return metrics


def measure_inference_latency(model, processor, dataset, num_samples=500, device="cuda"):
    """
    Measure average inference latency and peak GPU memory during generation.
    Runs after training to benchmark how fast the model generates captions.

    Args:
        model: the fine-tuned model
        processor: the tokenizer/image processor
        dataset: validation dataset to sample from
        num_samples: how many images to test (default 500)
        device: GPU device
    """
    from data_pipeline import CAPTION_PROMPT

    model.eval()
    num_samples = min(num_samples, len(dataset))

    # Reset memory counter so we only measure inference memory
    torch.cuda.reset_peak_memory_stats()

    # Set padding side to left for generation (required by LLaVA)
    processor.tokenizer.padding_side = "left"

    latencies = []
    for i in range(num_samples):
        sample = dataset[i]
        image = sample["image"]

        # Build inference conversation (user prompt only, no assistant response)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": CAPTION_PROMPT},
                ],
            },
        ]

        text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, images=image, return_tensors="pt").to(device)

        # Time the generation
        torch.cuda.synchronize()
        start = time.time()

        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=256, do_sample=False)

        torch.cuda.synchronize()
        latencies.append(time.time() - start)

    # Restore padding side for training
    processor.tokenizer.padding_side = "right"

    peak_memory_inference_gb = torch.cuda.max_memory_allocated() / (1024**3)
    avg_latency = sum(latencies) / len(latencies)

    metrics = {
        "inference_avg_latency_sec": round(avg_latency, 4),
        "inference_peak_gpu_memory_gb": round(peak_memory_inference_gb, 2),
        "inference_num_samples": num_samples,
    }
    print(f"Inference latency: {avg_latency:.4f}s avg over {num_samples} images")
    print(f"Inference peak GPU memory: {peak_memory_inference_gb:.2f} GB")
    return metrics


def plot_training_curves(trainer, output_dir, run_name):
    """
    Plot training loss and validation loss curves and save as PNG.

    The Trainer logs metrics at each logging_step (training loss)
    and each epoch (eval loss). We extract these from the log history
    and plot them together.
    """
    log_history = trainer.state.log_history

    # Extract training loss (logged at each logging_step)
    train_steps = [entry["step"] for entry in log_history if "loss" in entry]
    train_losses = [entry["loss"] for entry in log_history if "loss" in entry]

    # Extract eval loss (logged at each epoch)
    eval_steps = [entry["step"] for entry in log_history if "eval_loss" in entry]
    eval_losses = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]

    # Plot 1: Training loss
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(train_steps, train_losses, color="blue", alpha=0.7)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    train_plot_path = os.path.join(output_dir, "train_loss.png")
    fig1.savefig(train_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # Plot 2: Train vs Eval loss
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(train_steps, train_losses, label="Train", color="blue", alpha=0.5)
    ax2.plot(eval_steps, eval_losses, label="Eval", color="red", marker="o")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    eval_plot_path = os.path.join(output_dir, "train_vs_eval_loss.png")
    fig2.savefig(eval_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    print(f"Loss plots saved to: {output_dir}")
    return train_plot_path, eval_plot_path


# ============================================================
# 7. MAIN TRAINING FUNCTION
# Orchestrates everything: load model → apply PEFT → train → save
# ============================================================
def main():
    args = parse_args()

    # Create a unique run name for this experiment
    run_name = f"llava-ov-{args.model_size}_{args.peft_method}"
    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)

    # Check if this is the main process (rank 0) for multi-GPU training
    # Only rank 0 should log to wandb, save metrics, and print
    is_main_process = int(os.environ.get("RANK", 0)) == 0

    print(f"{'='*60}")
    print(f"Experiment: {run_name}")
    print(f"Model: {MODEL_REGISTRY[args.model_size]}")
    print(f"PEFT: {args.peft_method}")
    print(f"Target modules: {args.target_modules}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")

    # --- Initialize wandb for experiment tracking (rank 0 only) ---
    if is_main_process:
        wandb.init(
            project="imageclefmed-caption-2026",
            name=run_name,
            config={
                "model_size": args.model_size,
                "model_id": MODEL_REGISTRY[args.model_size],
                "peft_method": args.peft_method,
                "target_modules": args.target_modules,
                "lora_r": 16,
                "lora_alpha": 32,
                "learning_rate": LR_REGISTRY[args.model_size],
                "batch_size_per_gpu": 1,
                "grad_accum_steps": 2,
                "num_gpus": 8,
            },
        )

    # --- Load processor ---
    # The processor handles both image preprocessing and text tokenization
    model_id = MODEL_REGISTRY[args.model_size]
    processor = AutoProcessor.from_pretrained(model_id)

    # Set padding side to right for training (left for generation/inference)
    processor.tokenizer.padding_side = "right"

    # --- Load model ---
    # Quantization config is only applied for QLoRA/QDoRA
    quant_config = get_quantization_config(args.peft_method)

    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,       # Load weights sequentially to save RAM
        "attn_implementation": "sdpa",  # PyTorch's built-in efficient attention
    }

    # Get local rank for multi-GPU training (set by torchrun)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if quant_config:
        # QLoRA/QDoRA: quantized weights must load directly onto the correct GPU
        model_kwargs["quantization_config"] = quant_config
        model_kwargs["device_map"] = {"": local_rank}
    # LoRA/DoRA: no device_map — Trainer handles device placement in DDP

    print(f"Loading model: {model_id}...")
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_id,
        **model_kwargs,
    )

    # For quantized models, prepare for k-bit training
    # This fixes batch norm and layer norm for quantized training
    if quant_config:
        model = prepare_model_for_kbit_training(model)

    # --- Apply PEFT ---
    peft_config = get_peft_config(args.peft_method, args.target_modules)
    model = get_peft_model(model, peft_config)

    # Log parameter counts and save architecture
    param_metrics = log_model_metrics(model, output_dir)
    if is_main_process:
        wandb.log(param_metrics)

    # --- Validate tokenizer ---
    print(f"\nTokenizer info:")
    print(f"  pad_token_id: {processor.tokenizer.pad_token_id}")
    print(f"  eos_token_id: {processor.tokenizer.eos_token_id}")
    if hasattr(processor, "image_token_id"):
        print(f"  image_token_id: {processor.image_token_id}")

    # --- Load datasets ---
    print("Loading datasets...")
    train_dataset, valid_dataset = get_datasets(args.dataset_dir)

    # --- Set up training ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,

        # Batch size: 1 per GPU x 2 accumulation x 8 GPUs = effective batch of 16
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=2,

        # Learning rate with warmup
        learning_rate=LR_REGISTRY[args.model_size],
        warmup_ratio=0.03,
        weight_decay=0.01,
        optim="adamw_torch",

        # Training duration
        num_train_epochs=10,  # Early stopping will likely trigger before this

        # Evaluation and saving — every 500 steps
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,              # Keep best + latest checkpoint (saves disk)
        load_best_model_at_end=True,     # After training, load the best checkpoint
        metric_for_best_model="eval_loss",
        greater_is_better=False,         # Lower eval_loss = better model

        # Precision
        bf16=True,

        # Logging
        logging_steps=50,
        report_to="wandb",

        # Memory optimization
        gradient_checkpointing=True,     # Trade compute for memory
        dataloader_num_workers=8,        # Parallel data loading
        remove_unused_columns=False,     # Keep all columns (needed for custom collator)

        # Distributed timeout — increased from 30 min default to 2 hours.
        # Multi-day 72B runs occasionally see one rank fall behind on a slow batch
        # (Lustre hiccup, large anyres image expansion, OS jitter); we want
        # patience for that without sacrificing visibility into a real hang.
        ddp_timeout=7200,
    )

    # Data collator — handles image preprocessing + tokenization per batch
    collator = LlavaCaptionCollator(processor)

    # --- Validate a sample batch before training ---
    print("\nValidating collator on a sample batch...")
    sample_batch = [train_dataset[i] for i in range(2)]
    sample_output = collator(sample_batch)
    sample_labels = sample_output["labels"]
    masked = (sample_labels == -100).sum().item()
    unmasked = (sample_labels != -100).sum().item()
    total = sample_labels.numel()
    print(f"  Input shape: {sample_output['input_ids'].shape}")
    print(f"  Labels: {masked} masked, {unmasked} unmasked, {total} total")
    print(f"  Unmasked ratio: {unmasked/total*100:.1f}%")
    assert unmasked > 0, "FATAL: All labels are masked! Model cannot learn."
    print("  Collator validation PASSED")

    # Trainer — HuggingFace's training orchestrator
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=4),
        ],
    )

    # --- Train ---
    # Resume support: if --resume_from_checkpoint was passed, restore from disk.
    #   "auto"        → Trainer auto-detects the latest checkpoint in output_dir
    #   <path>        → load that specific checkpoint dir
    #   None / unset  → train from scratch
    resume = args.resume_from_checkpoint
    if resume == "auto":
        resume = True
    elif resume in (None, "", "false", "False", "no"):
        resume = None

    if resume:
        print(f"Resuming training from checkpoint: {resume}")
    else:
        print("Starting training from scratch...")
    train_start = time.time()
    peak_memory_training_gb = 0

    train_result = trainer.train(resume_from_checkpoint=resume)

    train_time = time.time() - train_start
    peak_memory_training_gb = torch.cuda.max_memory_allocated() / (1024**3)
    epochs_completed = train_result.metrics.get("epoch", 0)

    print(f"Training completed in {train_time / 3600:.2f} hours")
    print(f"Peak GPU memory (training): {peak_memory_training_gb:.2f} GB")
    print(f"Epochs completed: {epochs_completed}")

    # --- Save best adapter ---
    # load_best_model_at_end=True means the best checkpoint (lowest eval_loss)
    # is already loaded. We save it to a clean "best_adapter" directory
    # so it's always easy to find for inference.
    best_adapter_dir = os.path.join(output_dir, "best_adapter")
    os.makedirs(best_adapter_dir, exist_ok=True)
    trainer.save_model(best_adapter_dir)
    processor.save_pretrained(best_adapter_dir)
    print(f"Best adapter saved to: {best_adapter_dir}")

    # --- Plot loss curves ---
    if is_main_process:
        train_plot, eval_plot = plot_training_curves(trainer, output_dir, run_name)
        wandb.log({
            "train_loss_plot": wandb.Image(train_plot),
            "train_vs_eval_loss_plot": wandb.Image(eval_plot),
        })

    # --- Post-training metrics (rank 0 only) ---
    if not is_main_process:
        return

    # Measure adapter checkpoint size
    adapter_size_mb = sum(
        os.path.getsize(os.path.join(best_adapter_dir, f))
        for f in os.listdir(best_adapter_dir)
        if f.endswith((".safetensors", ".bin"))
    ) / (1024**2)

    # Measure inference latency on 500 validation images
    print("\nMeasuring inference latency...")
    inference_metrics = measure_inference_latency(
        model, processor, valid_dataset, num_samples=500
    )

    # --- Collect all efficiency metrics into one dict ---
    all_metrics = {
        # Before training
        **param_metrics,
        # Training
        "training_time_total_hours": round(train_time / 3600, 2),
        "training_time_per_epoch_hours": round(train_time / 3600 / max(epochs_completed, 1), 2),
        "peak_gpu_memory_training_gb": round(peak_memory_training_gb, 2),
        "epochs_to_convergence": epochs_completed,
        "train_loss": train_result.metrics.get("train_loss", 0),
        "eval_loss": train_result.metrics.get("eval_loss", 0),
        # Inference
        **inference_metrics,
        # Adapter size
        "adapter_size_mb": round(adapter_size_mb, 2),
        # Run config (for easy reference later)
        "model_size": args.model_size,
        "peft_method": args.peft_method,
        "model_id": MODEL_REGISTRY[args.model_size],
        "target_modules": args.target_modules,
        # PEFT config
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "use_dora": args.peft_method in ("dora", "qdora"),
        "quantized": args.peft_method in ("qlora", "qdora"),
        # Training config
        "learning_rate": LR_REGISTRY[args.model_size],
        "effective_batch_size": 1 * 2 * 8,  # per_device * grad_accum * num_gpus
        "gradient_checkpointing": True,
        "optimizer": "adamw_torch",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "precision": "bfloat16",
        "attn_implementation": "sdpa",
        "early_stopping_patience": 4,
    }

    if is_main_process:
        # Log everything to wandb
        wandb.log(all_metrics)

        # Save metrics to JSON for offline comparison
        metrics_path = os.path.join(output_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(all_metrics, f, indent=2)

        wandb.finish()

    # --- Print summary ---
    print(f"\n{'='*60}")
    print(f"EXPERIMENT COMPLETE: {run_name}")
    print(f"{'='*60}")
    print(f"Trainable params:        {param_metrics['trainable_params']:,} ({param_metrics['trainable_pct']}%)")
    print(f"Training time:           {all_metrics['training_time_total_hours']} hrs ({all_metrics['training_time_per_epoch_hours']} hrs/epoch)")
    print(f"Epochs to convergence:   {epochs_completed}")
    print(f"Peak GPU mem (training): {peak_memory_training_gb:.2f} GB")
    print(f"Peak GPU mem (infer):    {inference_metrics['inference_peak_gpu_memory_gb']} GB")
    print(f"Inference latency:       {inference_metrics['inference_avg_latency_sec']}s avg")
    print(f"Adapter size:            {adapter_size_mb:.2f} MB")
    print(f"Best adapter:            {best_adapter_dir}")
    print(f"All metrics:             {metrics_path}")
    print("Done!")


if __name__ == "__main__":
    main()
