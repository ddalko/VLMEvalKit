#!/bin/bash

# Output directory configuration
OUTPUT_DIR="/workspace/outputs"
MODEL_NAME="/workspace/snapshot/internvl3_5_38b_2000"

python eval.py \
    --benchmark_name CRUX \
    --model_name_of_path ${MODEL_NAME} \
    --output_dir ${OUTPUT_DIR}/CRUX/ \
    --temperature 0 \
    --max_new_tokens 1024 \
    --use_cache \
    --use_cot

echo "Evaluation completed!"
echo "Results saved in: ${OUTPUT_DIR}/CRUX/"
