#!/bin/bash
#SBATCH --job-name=clef-capture
#SBATCH --account=bfxe-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs/clef_capture_%j.out
#SBATCH --error=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs/clef_capture_%j.err

module load miniforge3-python
eval "$(conda shell.bash hook)"
conda activate /projects/bfxe/mhoque/envs/vlm_med

export HF_HOME=/work/nvme/bfxe/mhoque/hf_cache
export TRANSFORMERS_CACHE=/work/nvme/bfxe/mhoque/hf_cache
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs

cd /projects/bfxe/mhoque/imageclefmed2026/scripts

# CLEF 8-image production capture (qlora|qdora). Same A100-40GB hardware as the
# n=983 validation diagnostics — keeps the capture environment identical so the
# Phase 1 layer diagnostics remain comparable to the production run.
#
# Output structure:
#   results/explainability/captures/{variant}/clef/
#     module_paths.txt
#     resolved_token_ids.json
#     dependency_versions.json
#     capture_config.json
#     manifest.csv
#     sample_<image_id>/attention.npz
#
# Time budget: 8 images × ~5 s/image + ~30 s warm-up = under 2 min compute.
# 15 min wall maximizes scheduling priority (still ~7× actual runtime).
#
# Usage:
#   sbatch --export=ALL,VARIANT=qlora configs/slurm/clef_capture.sh
#   sbatch --export=ALL,VARIANT=qdora configs/slurm/clef_capture.sh

python clef_capture.py \
    --variant ${VARIANT:-qlora} \
    --model_size ${MODEL_SIZE:-0.5b}

echo "CLEF capture complete: variant=${VARIANT:-qlora} model=${MODEL_SIZE:-0.5b}"

# --- Copy SLURM logs into per-variant directory (in addition to the unified location) ---
# SBATCH --output / --error directives are static and cannot expand env vars,
# so we duplicate the logs into the variant subdir at the end of the job.
SHARED_LOG_DIR=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs
VARIANT_LOG_DIR=/projects/bfxe/mhoque/imageclefmed2026/results/explainability/${MODEL_SIZE:-0.5b}/logs/${VARIANT:-qlora}
mkdir -p "$VARIANT_LOG_DIR"
SHARED_OUT="$SHARED_LOG_DIR/clef_capture_${SLURM_JOB_ID}.out"
SHARED_ERR="$SHARED_LOG_DIR/clef_capture_${SLURM_JOB_ID}.err"
DEST_TAG="${SLURM_JOB_ID}_clef"
[ -f "$SHARED_OUT" ] && cp -f "$SHARED_OUT" "$VARIANT_LOG_DIR/${DEST_TAG}.out"
[ -f "$SHARED_ERR" ] && cp -f "$SHARED_ERR" "$VARIANT_LOG_DIR/${DEST_TAG}.err"
echo "Logs copied to: $VARIANT_LOG_DIR/${DEST_TAG}.{out,err}"
