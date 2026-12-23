#!/bin/bash
#SBATCH --job-name=gen-0.5b-qlora
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/medical-vlm-explainability/results/llava-ov-0.5b_qlora/slurm_%j.out
#SBATCH --error=/path/to/medical-vlm-explainability/results/llava-ov-0.5b_qlora/slurm_%j.err

# --- Environment setup ---
module load miniforge3-python
eval "$(conda shell.bash hook)"
conda activate /path/to/envs/vlm_med

export HF_HOME=/path/to/hf_cache
export TRANSFORMERS_CACHE=/path/to/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /path/to/medical-vlm-explainability/results/llava-ov-0.5b_qlora

# --- Generate validation captions ---
cd /path/to/medical-vlm-explainability/scripts

python generate_captions.py \
    --model_size 0.5b \
    --peft_method qlora \
    --adapter_path /path/to/medical-vlm-explainability/checkpoints/llava-ov-0.5b_qlora/best_adapter \
    --dataset_dir /path/to/datasets/ImageCLEFmed_2026/dev_caption \
    --split valid \
    --output_path /path/to/medical-vlm-explainability/results/llava-ov-0.5b_qlora/submission_valid.csv

echo "Caption generation complete: llava-ov-0.5b_qlora"
