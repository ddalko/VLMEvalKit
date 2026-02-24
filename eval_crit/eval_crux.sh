#!/bin/bash

# Output directory configuration
OUTPUT_DIR="/fsx/VLM/internvl3_5/code/VLMEvalKit/outputs"
# MODEL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/crit_internvl3_5_8b_sft/en_system_prompt_16k/checkpoint-438"
MODL_NAME="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/InternVL3.5-38B-CRIT/260129/checkpoint-329"

CUDA_VISIBLE_DEVICES=0 python eval.py \
    --benchmark_name CRUX \
    --model_name_or_path ${MODEL_NAME} \
    --temperature 0 \
    --max_new_tokens 1024 \
    --use_cache \
    --use_cot \
    --output_dir ${OUTPUT_DIR}