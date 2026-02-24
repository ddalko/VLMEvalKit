#!/bin/bash
#SBATCH --job-name=merge-eval-26000
#SBATCH --output=./38b_logs/merge_eval_%x_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00

# Activate virtual environment
source /fsx/VLM/envs/vlmeval/bin/activate

# Set working directory
cd /fsx/VLM/internvl3_5/code/VLMEvalKit

# Model configuration
MODEL_NAME="InternVL3_5-38B-LoRA-merged-26000"
WORK_DIR="outputs/${MODEL_NAME}/T20260223_G2c25371d"

# Benchmarks to evaluate (completed ones with all 8 pkl files)
DATASETS="MMMU_DEV_VAL MathVista_MINI MathVision MathVerse_MINI_Vision_Only"

echo "=========================================="
echo "SLURM Job Name: ${SLURM_JOB_NAME}"
echo "SLURM Job ID: ${SLURM_JOB_ID}"
echo "Model: ${MODEL_NAME}"
echo "Work Directory: ${WORK_DIR}"
echo "Datasets: ${DATASETS}"
echo "=========================================="

# Check if OpenAI API key is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo "⚠️  Warning: OPENAI_API_KEY is not set"
    echo "⚠️  Some benchmarks (MathVista, MathVision, MathVerse) may fail"
    echo "⚠️  Please set OPENAI_API_KEY in .env file or environment"
fi

# Install missing dependencies if needed
echo "Checking dependencies..."
pip list | grep latex2sympy2 > /dev/null
if [ $? -ne 0 ]; then
    echo "Installing latex2sympy2..."
    pip install latex2sympy2
fi

# Run merge and evaluate
python merge_and_evaluate.py \
    --model ${MODEL_NAME} \
    --work-dir ${WORK_DIR} \
    --datasets ${DATASETS} \
    --world-size 8 \
    --nproc 8

echo "=========================================="
echo "Evaluation completed!"
echo "Results saved in: ./outputs/${MODEL_NAME}/"
echo "=========================================="
