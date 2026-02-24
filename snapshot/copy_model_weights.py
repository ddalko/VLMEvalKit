#!/usr/bin/env python3
"""
Script to copy model weight files from remote server using scp.
Only copies essential model files, excluding optimizer states and training artifacts.
"""

import os
import subprocess
from pathlib import Path

# Configuration
REMOTE_USER = "ubuntu"
REMOTE_HOST = "3.39.51.180"
SSH_KEY = "/workspace/snapshot/kait-gpu-0003-ed.pem"
CHECKPOINT_STEP = "checkpoint-300"
# REMOTE_DIR = f"/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/260210_38b_LoRA_sft_stage2_only_full/260210_38b_LoRA_sft_stage2_only_full/{CHECKPOINT_STEP}"
# LOCAL_DIR = f"/workspace/snapshot/260222_38b_LoRA_sft_crit_mantis/{CHECKPOINT_STEP}"
# REMOTE_DIR = f"/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/260223_38b_LoRA_sft_crit_mantis/260223_38b_LoRA_sft_crit_mantis/{CHECKPOINT_STEP}"
# LOCAL_DIR = f"/workspace/snapshot/260223_38b_LoRA_sft_crit_mantis/{CHECKPOINT_STEP}"
REMOTE_DIR=f"/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/260224_38b_LoRA_sft_crit_mantis_only_en/260224_38b_LoRA_sft_crit_mantis_only_en/{CHECKPOINT_STEP}"
LOCAL_DIR = f"/workspace/snapshot/260224_38b_LoRA_sft_crit_mantis_only_en/{CHECKPOINT_STEP}"

# Files to include (model weights and configs only)
INCLUDE_PATTERNS = [
    "*.safetensors",           # Model weight files
    "*.json",                  # Config files
    "*.txt",                   # Tokenizer files (merges.txt, vocab.txt, etc.)
    "*.jinja",                 # Chat templates
    "*.model",                 # Tokenizer model files
]

# Files/directories to exclude (optimizer states and training artifacts)
EXCLUDE_PATTERNS = [
    "global_step*",            # Optimizer states directory
    "*optim_states.pt",        # Optimizer state files
    "rng_state_*.pth",         # Random number generator states
    "trainer_state.json",      # Training state
    "training_args.bin",       # Training arguments
    "optimizer.pt",            # Optimizer checkpoint
    "scheduler.pt",            # Scheduler checkpoint
]

def copy_model_weights():
    """Copy only model weight files from remote server, excluding training artifacts."""

    # Create local directory if it doesn't exist
    os.makedirs(LOCAL_DIR, exist_ok=True)
    print(f"Local directory: {LOCAL_DIR}")
    print(f"Remote directory: {REMOTE_DIR}")
    print(f"{'='*60}\n")

    print("📦 Copying ONLY model weight files:")
    print("  ✓ *.safetensors (model weights)")
    print("  ✓ *.json (configs)")
    print("  ✓ *.txt (tokenizer)")
    print("  ✓ *.jinja (templates)")
    print("\n🚫 Excluding:")
    print("  ✗ optimizer states")
    print("  ✗ RNG states")
    print("  ✗ training artifacts")
    print(f"\n{'='*60}\n")


    # Build rsync command (better for selective copying than scp)
    remote_path = f"{REMOTE_USER}@{REMOTE_HOST}:{REMOTE_DIR}/"

    # Build include/exclude arguments
    rsync_args = [
        "rsync",
        "-avz",  # archive, verbose, compress
        "-e", f"ssh -i {SSH_KEY} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null",
        "--progress",  # Show progress
    ]

    # Add include patterns
    for pattern in INCLUDE_PATTERNS:
        rsync_args.extend(["--include", pattern])

    # Add exclude patterns
    for pattern in EXCLUDE_PATTERNS:
        rsync_args.extend(["--exclude", pattern])

    # Exclude everything else in subdirectories but include the files we want
    rsync_args.extend([
        "--exclude", "*/",  # Exclude all directories (like global_step*)
        remote_path,
        LOCAL_DIR
    ])

    print(f"Running command:")
    print(f"  rsync -avz -e 'ssh -i {SSH_KEY}' {remote_path} {LOCAL_DIR}")
    print(f"  (with include/exclude filters)\n")
    print(f"{'='*60}")
    print("Copying files... (this may take a while)")
    print(f"{'='*60}\n")

    try:
        result = subprocess.run(
            rsync_args,
            text=True,
            timeout=3600  # 1 hour timeout
        )

        if result.returncode == 0:
            print(f"\n{'='*60}")
            print("✓ Successfully copied model weight files!")
            print(f"{'='*60}")

            # Show what was copied
            print("\n📊 Verifying copied files:")
            verify_cmd = f"ls -lh {LOCAL_DIR}/*.safetensors {LOCAL_DIR}/*.json 2>/dev/null | wc -l"
            subprocess.run(verify_cmd, shell=True)

            return True
        else:
            print(f"\n{'='*60}")
            print("✗ Failed to copy files")
            print(f"Exit code: {result.returncode}")
            print(f"{'='*60}")
            return False

    except subprocess.TimeoutExpired:
        print(f"\n{'='*60}")
        print("✗ Operation timed out (exceeded 1 hour)")
        print(f"{'='*60}")
        return False
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"✗ Error occurred: {str(e)}")
        print(f"{'='*60}")
        return False

def main():
    print(f"\n{'='*60}")
    print("MODEL WEIGHTS COPY SCRIPT (SELECTIVE)")
    print(f"{'='*60}\n")

    success = copy_model_weights()

    if success:
        print(f"\n✅ Model weight files copied to: {LOCAL_DIR}")
        print(f"💾 Disk space saved by excluding optimizer states!")

    return success

if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
