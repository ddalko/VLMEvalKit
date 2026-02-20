#!/bin/bash

# Output directory configuration
OUTPUT_DIR="/workspace/outputs"
MODEL_NAME="/workspace/snapshot/internvl3_5_38b_7000"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_26000"
# MODEL_NAME="/workspace/snapshot/260210_38b_LoRA_sft_stage2_only_full/checkpoint-25000-merged"
# MODEL_NAME="OpenGVLab/InternVL3_5-38B-Pretrained"

export CUDA_VISIBLE_DEVICES=2,3

CUDA_VISIBLE_DEVICES=2,3 python eval.py \
    --benchmark_name CRUX \
    --model_name_of_path ${MODEL_NAME} \
    --output_dir ${OUTPUT_DIR}/CRUX/ \
    --temperature 0 \
    --max_new_tokens 1024 \
    --use_cache \
    --use_cot \
    --use_vllm \
    --tensor_parallel_size 2

# CUDA_VISIBLE_DEVICES=2,3 python eval.py \
#     --benchmark_name CRUX \
#     --model_name_of_path ${MODEL_NAME} \
#     --output_dir ${OUTPUT_DIR}/CRUX/ \
#     --temperature 0 \
#     --max_new_tokens 1024 \
#     --use_cache \
#     --use_cot

echo "Evaluation completed!"
echo "Results saved in: ${OUTPUT_DIR}/CRUX/"
