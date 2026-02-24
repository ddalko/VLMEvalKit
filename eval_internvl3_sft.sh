#!/bin/bash
#SBATCH --job-name=InternVL3_5-38B-LoRA-merged-30000
#SBATCH --output=./logs/eval_internvl3_sft_%j.log
#SBATCH --error=./logs/eval_internvl3_sft_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=560G

# Activate virtual environment
source /fsx/VLM/envs/vlmeval/bin/activate

# Set working directory
cd /fsx/VLM/internvl3_5/code/VLMEvalKit

# InternVL-3 Model name
# MODEL_NAME="InternVL3-8B-SFT"

# InternVL-3.5 1B Model name
# MODEL_NAME="InternVL3_5-1B-Pretrained"
# MODEL_NAME="InternVL3_5-1B-llava"

# InternVL-3.5 8B Model name
# MODEL_NAME="InternVL3_5-8B"
# MODEL_NAME="InternVL3_5-8B-keti-30M-except-r1-SFT"
# MODEL_NAME="InternVL3_5-8B-crit"
# MODEL_NAME="InternVL3_5-8B-crit-OCRBench"
# MODEL_NAME="InternVL3_5-8B-260126"
# MODEL_NAME="InternVL3_5-8B-nemotron-v2"
# MODEL_NAME="InternVL3_5-8B-crit"
# MODEL_NAME="InternVL3_5-8B-crit-korean"
# MODEL_NAME="InternVL3_5-8B-llava"
# MODEL_NAME="InternVL3_5-8B-llava-1-epoch"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-4-6"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-4-6-12000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-4000"

# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-10000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-12000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-20000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-30000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-40000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-42000"

# MODEL_NAME="InternVL3_5-8B-llava-crit"
# MODEL_NAME="InternVL3_5-8B-llava-r1"
# MODEL_NAME="InternVL3_5-8B-llava-crit-r1"
# MODEL_NAME="InternVL3_5-8B-llava-crit-cot"
# MODEL_NAME="InternVL3_5-8B-llava-crit-direct"

# MODEL_NAME="InternVL3_5-8B-Pretrained"
# MODEL_NAME="InternVL3_5-8B-Instruct"
# MODEL_NAME="InternVL3_5-8B-finevision"

# InternVL-3.5 38B Model name
# MODEL_NAME="InternVL3_5-38B"
# MODEL_NAME="InternVL3_5-38B-Pretrained"
# MODEL_NAME="InternVL3_5-38B-TextVQA"
# MODEL_NAME="InternVL3_5-38B-stage2-only-1000"
# MODEL_NAME="InternVL3_5-38B-stage2-only-2000"

# LoRA Fine-tuned model
# MODEL_NAME="InternVL3_5-38B-LoRA-merged-26000"
MODEL_NAME="InternVL3_5-38B-LoRA-merged-30000"

# Benchmarks to evaluate
# BENCHMARKS="MMBench_DEV_EN OCRBench ChartQA DocVQA_VAL"
# BENCHMARKS="MMBench_DEV_EN OCRBench"
# BENCHMARKS="MMBench_DEV_EN"
# BENCHMARKS="OCRBench"
# BENCHMARKS="TextVQA_VAL"
# BENCHMARKS="MMBench_DEV_EN OCRBench MuirBench MMMU_DEV_VAL MMStar"
# BENCHMARKS="MMBench_DEV_EN OCRBench MMMU_DEV_VAL MMStar"
BENCHMARKS="AI2D_TEST ChartQA_TEST TextVQA_VAL DocVQA_TEST InfoVQA_TEST OCRBench SEEDBench2_Plus CharXiv_descriptive_val CharXiv_reasoning_val VCR_EN_EASY_ALL"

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
