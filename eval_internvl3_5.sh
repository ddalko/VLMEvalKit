# InternVL-3.5 8B Model name
# MODEL_NAME="InternVL3_5-8B"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-4-6"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-4-6-12000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-4000"

# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-30000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-40000"
# MODEL_NAME="InternVL3_5-8B-llava-stage-2-only-42000"

# InternVL-3.5 38B Model name
# MODEL_NAME="InternVL3_5-38B-Pretrained"
# MODEL_NAME="InternVL3_5-38B-LoRA-merged-2000"
# MODEL_NAME="InternVL3_5-38B-LoRA-merged-7000"
MODEL_NAME="InternVL3_5-38B-LoRA-merged-26000"

# Benchmarks to evaluate
# BENCHMARKS="MMBench_DEV_EN OCRBench ChartQA DocVQA_VAL"
# BENCHMARKS="MMBench_DEV_EN OCRBench MuirBench MMMU_DEV_VAL MMStar"
BENCHMARKS="MMBench_DEV_EN OCRBench MMAtar"

export CUDA_VISIBLE_DEVICES=2,3

# Create log directory
LOG_DIR="./logs"
mkdir -p ${LOG_DIR}

# Generate timestamp for log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/${MODEL_NAME}_${TIMESTAMP}.log"

echo "Starting evaluation for model: ${MODEL_NAME}"
echo "Benchmarks: ${BENCHMARKS}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Log file: ${LOG_FILE}"

# nproc_per_node=8 means 8 parallel processes (one per GPU)
python run.py \
    --data ${BENCHMARKS} \
    --model ${MODEL_NAME} \
    --verbose 2>&1 | tee ${LOG_FILE}

echo "Evaluation completed!"
echo "Results saved in: ./outputs/${MODEL_NAME}/"
echo "Log saved in: ${LOG_FILE}"
