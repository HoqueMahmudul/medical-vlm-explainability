#!/bin/bash
#SBATCH --job-name=attn-explain
#SBATCH --account=bfxe-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs/attn_explain_%j.out
#SBATCH --error=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs/attn_explain_%j.err

module load miniforge3-python
eval "$(conda shell.bash hook)"
conda activate /projects/bfxe/mhoque/envs/vlm_med

export HF_HOME=/work/nvme/bfxe/mhoque/hf_cache
export TRANSFORMERS_CACHE=/work/nvme/bfxe/mhoque/hf_cache
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs

cd /projects/bfxe/mhoque/imageclefmed2026/scripts

# Per ImageCLEF hand-off: VARIANT (qlora|qdora) controls adapter path AND output namespace.
# QLoRA = primary CLEF submission. QDoRA = comparison run for the paper.
#
# Output structure: results/explainability/captures/{variant}/{split}/sample_*/attention.npz
#                   results/explainability/captures/{variant}/{module_paths,resolved_token_ids,dependency_versions}.json
#                   results/explainability/captures/{variant}/{split}/capture_config.json (seed, num_samples, image_ids)
#
# Time budget @ ~5 s/image on A100 (post warm-up):
#   n=10   : ~1 min       (sanity)
#   n=100  : ~10 min      (extended sanity)
#   n=1000 : ~90 min      (Phase 1 analysis-grade — what 3h limit is for)
#
# Usage:
#   QLoRA Phase 1 analysis (n=1000): sbatch --export=ALL,VARIANT=qlora,SPLIT=validation,NUM_SAMPLES=1000 configs/slurm/attention_explainability.sh
#   QDoRA Phase 1 analysis (n=1000): sbatch --export=ALL,VARIANT=qdora,SPLIT=validation,NUM_SAMPLES=1000 configs/slurm/attention_explainability.sh
#   QLoRA CLEF submission (8 imgs):  sbatch --export=ALL,VARIANT=qlora,SPLIT=clef configs/slurm/attention_explainability.sh
#   QDoRA CLEF submission (8 imgs):  sbatch --export=ALL,VARIANT=qdora,SPLIT=clef configs/slurm/attention_explainability.sh
#   Quick sanity (n=1):              sbatch --export=ALL,VARIANT=qlora,SPLIT=validation,NUM_SAMPLES=1 configs/slurm/attention_explainability.sh
#
# Per-partition CPU caps on Delta (use when overriding --cpus-per-task on the command line for full-node 72B runs):
#   gpuA100x4 :  64 cores/node
#   gpuA100x8 : 128 cores/node, RealMemory ~2 TB
#   gpuH200x8 :  96 cores/node, RealMemory ~2 TB   <-- NOTE: H200 has FEWER CPUs than A100x8
# Asking for more CPUs than the partition allows triggers:
#   "sbatch: error: CPU count per node can not be satisfied"
#
# Full-node 72B example (H200x8, all 8 GPUs, max CPUs, all RAM):
#   sbatch --export=ALL,VARIANT=qdora,MODEL_SIZE=72b,SPLIT=validation,NUM_SAMPLES=1000 \
#     --partition=gpuH200x8 --gpus-per-node=8 --cpus-per-task=96 --mem=0 --time=04:00:00 \
#     configs/slurm/attention_explainability.sh

python attention_explainability.py \
    --variant ${VARIANT:-qlora} \
    --model_size ${MODEL_SIZE:-0.5b} \
    --split ${SPLIT:-validation} \
    --num_samples ${NUM_SAMPLES:-10}

echo "Attention explainability complete: variant=${VARIANT:-qlora} model=${MODEL_SIZE:-0.5b} split=${SPLIT:-validation} N=${NUM_SAMPLES:-10}"

# --- Copy SLURM logs into per-variant directory (in addition to the unified location) ---
# SBATCH --output / --error directives are static and cannot expand env vars,
# so we duplicate the logs into the variant subdir at the end of the job.
# The unified location keeps the historical archive; the per-variant copy makes
# it easy to find the log for a specific variant + split.
SHARED_LOG_DIR=/projects/bfxe/mhoque/imageclefmed2026/results/attn_explainability_logs
VARIANT_LOG_DIR=/projects/bfxe/mhoque/imageclefmed2026/results/explainability/${MODEL_SIZE:-0.5b}/logs/${VARIANT:-qlora}
mkdir -p "$VARIANT_LOG_DIR"
SHARED_OUT="$SHARED_LOG_DIR/attn_explain_${SLURM_JOB_ID}.out"
SHARED_ERR="$SHARED_LOG_DIR/attn_explain_${SLURM_JOB_ID}.err"
DEST_TAG="${SLURM_JOB_ID}_${SPLIT:-validation}_n${NUM_SAMPLES:-10}"
[ -f "$SHARED_OUT" ] && cp -f "$SHARED_OUT" "$VARIANT_LOG_DIR/${DEST_TAG}.out"
[ -f "$SHARED_ERR" ] && cp -f "$SHARED_ERR" "$VARIANT_LOG_DIR/${DEST_TAG}.err"
echo "Logs copied to: $VARIANT_LOG_DIR/${DEST_TAG}.{out,err}"
