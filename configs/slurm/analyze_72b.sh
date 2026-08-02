#!/bin/bash
#SBATCH --job-name=analyze-72b
#SBATCH --account=bfxe-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs/analyze_72b_%j.out
#SBATCH --error=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs/analyze_72b_%j.err

# ---------------------------------------------------------------------------
# Phase 1 explainability ANALYSIS (CPU-only) for 72B, both variants.
#
# This job reads the already-captured attention NPZs (no GPU compute — the GPU
# is requested only because this allocation has no CPU account; the node's CPUs
# do all the work). It is safe to re-run: the scripts overwrite only their own
# outputs under results/explainability/72b/{analysis,selection-none-here}.
#
# Reads:  results/explainability/72b/captures/{qlora,qdora}/validation/sample_*/attention.npz
#         (~65 GB per variant, read once by entropy + once by diagnostics)
# Writes: results/explainability/72b/analysis/{qlora,qdora}/layer_entropy.csv
#         results/explainability/72b/analysis/{qlora,qdora}/layer_diagnostics.csv
#         results/explainability/72b/analysis/{qlora,qdora}/top_patches_per_layer.json
#         results/explainability/72b/analysis/figs/phase1/*.pdf  (8 plots)
#
# Nothing here edits code or deletes prior work (0.5B / 7B artifacts untouched).
# ---------------------------------------------------------------------------

module load miniforge3-python
eval "$(conda shell.bash hook)"
conda activate /projects/bfxe/mhoque/envs/vlm_med

export HF_HOME=/work/nvme/bfxe/mhoque/hf_cache
export TRANSFORMERS_CACHE=/work/nvme/bfxe/mhoque/hf_cache
export HF_HUB_OFFLINE=1

mkdir -p /projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs
cd /projects/bfxe/mhoque/imageclefmed2026/scripts

set -e  # stop on first error so we don't silently half-finish

echo "==================================================================="
echo "STEP 1/3: layer entropy (qlora + qdora)"
echo "==================================================================="
python compute_layer_entropy.py     --variant qlora --also qdora --model_size 72b

echo "==================================================================="
echo "STEP 2/3: layer diagnostics (qlora + qdora)"
echo "==================================================================="
python compute_layer_diagnostics.py --variant qlora --also qdora --model_size 72b

echo "==================================================================="
echo "STEP 3/3: phase 1 plots (8 PDFs)"
echo "==================================================================="
python phase1_plots.py              --model_size 72b

echo "==================================================================="
echo "DONE. Analysis outputs under results/explainability/72b/analysis/"
echo "==================================================================="
