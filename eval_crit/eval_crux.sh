#!/bin/bash

# Output directory configuration
OUTPUT_DIR="/workspace/outputs"
#MODEL_NAME="/workspace/snapshot/internvl3_5_38b_7000"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_26000"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_30000"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_500"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_600"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_700"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_800"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_900"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_1000"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_1100"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_100"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_200"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_300"
# MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_1100"
# MODEL_NAME="OpenGVLab/InternVL3_5-38B-Pretrained"

# Eng only
MODEL_NAME="/workspace/snapshot/internvl3_5_38b_crit_en_300"

export CUDA_VISIBLE_DEVICES=2,3

CUDA_VISIBLE_DEVICES=2,3 python eval.py \
    --benchmark_name CRUX \
    --language en \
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
