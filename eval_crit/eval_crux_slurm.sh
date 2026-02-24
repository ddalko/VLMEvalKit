#!/bin/bash
#SBATCH --job-name=eval_crux
#SBATCH --nodelist=compute-st-kait-gpu-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=560G
#SBATCH --output=./logs/eval_crux/%j.log
#SBATCH --error=./logs/eval_crux/%j.err

LOG_DIR="./logs/eval_crux"
mkdir -p $LOG_DIR

# Activate virtual environment
source /fsx/VLM/envs/vlmeval/bin/activate

# Set working directory
cd /fsx/VLM/internvl3_5/code/VLMEvalKit/eval_crit

# Model configuration
MODEL_NAME="OpenGVLab/InternVL3_5-8B-Pretrained"
# MODEL_NAME="OpenGVLab/InternVL3_5-8B-Instruct"
# MODEL_NAME="OpenGVLab/InternVL3_5-8B"
# MODEL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/crit_internvl3_5_8b_sft/en_system_prompt_16k/checkpoint-438"
# MODEL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/InternVL3.5-38B-CRIT/260129/checkpoint-329"
# MODEL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/llava-8b"
# MODEL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/260202_sft_stage_2_4_6/260202_sft_stage_2_4_6/checkpoint-4000"
MODEL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/260202_sft_stage_2_4_6/260203_sft_stage_2_4_6/checkpoint-12000"
BENCHMARK_NAME="CRUX"
OUTPUT_DIR="/fsx/VLM/internvl3_5/code/VLMEvalKit/outputs"

# Get number of GPUs allocated by SLURM
NUM_GPUS=$(echo $SLURM_GPUS_ON_NODE | awk -F: '{print $NF}')
if [ -z "$NUM_GPUS" ]; then
    NUM_GPUS=1
fi

echo "Starting CRUX evaluation for model: ${MODEL_NAME}"
echo "Benchmark: ${BENCHMARK_NAME}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Number of GPUs: ${NUM_GPUS}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Run evaluation
CUDA_VISIBLE_DEVICES=0 python eval.py \
    --benchmark_name ${BENCHMARK_NAME} \
    --model_name_of_path ${MODEL_NAME} \
    --tensor_parallel_size ${NUM_GPUS} \
    --temperature 0 \
    --max_new_tokens 1024 \
    --use_cache \
    --use_cot \
    --output_dir ${OUTPUT_DIR}

echo "Evaluation completed!"
echo "Results saved in: ${OUTPUT_DIR}/${BENCHMARK_NAME}/"
