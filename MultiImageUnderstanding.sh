#!/bin/bash
#SBATCH --job-name=Multi-30000
#SBATCH --output=./38b_logs/%x_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=560G

# Activate virtual environment
source /fsx/VLM/envs/vlmeval/bin/activate

# Set working directory
cd /fsx/VLM/internvl3_5/code/VLMEvalKit

# Get SLURM job name for logging
JOB_NAME="${SLURM_JOB_NAME}"

# InternVL-3.5 38B Model name LoRA Fine-tuned model
# MODEL_NAME="InternVL3_5-38B-LoRA-merged-26000"
MODEL_NAME="InternVL3_5-38B-LoRA-merged-30000"

# Benchmarks to evaluate
# Not in VLMEvalKit: MantisEval MMIU MIRB
BENCHMARKS="BLINK MUIRBench MMT-Bench_VAL RealWorldQA MME-RealWorld WildVision R-Bench-Dis"

echo "=========================================="
echo "SLURM Job Name: ${JOB_NAME}"
echo "SLURM Job ID: ${SLURM_JOB_ID}"
echo "Starting evaluation for model: ${MODEL_NAME}"
echo "Benchmarks: ${BENCHMARKS}"
echo "Number of GPUs: 8"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Run evaluation with torchrun to utilize all 8 GPUs for faster evaluation
# nproc_per_node=8 means 8 parallel processes (one per GPU)
torchrun --nproc_per_node=8 --master_port=29500 run.py \
    --data ${BENCHMARKS} \
    --model ${MODEL_NAME} \
    --verbose

echo "Evaluation completed!"
echo "Results saved in: ./outputs/${MODEL_NAME}/"
