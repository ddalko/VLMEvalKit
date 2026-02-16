#!/usr/bin/env python3
"""
Script to copy CRIT dataset images from remote server using scp.
Reads JSON files from /workspace/data/CRIT/eval/ and copies all unique images.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Set

# Configuration
REMOTE_USER = "ubuntu"
REMOTE_HOST = "3.39.51.180"
SSH_KEY = "/workspace/kait-gpu-0003-ed.pem"
REMOTE_BASE_PATH = "/fsx/VLM/shared/data/raw/CRIT"
LOCAL_BASE_PATH = "/workspace/data/CRIT"
EVAL_DIR = "/workspace/data/CRIT/eval"

def get_remote_base_path(img_path: str) -> str:
    """Determine the correct remote base path based on the image path."""
    # SPIQA dataset has different base path
    if img_path.startswith('SPIQA_train_val_Images/'):
        return f"{REMOTE_BASE_PATH}/spiqa/train_val"
    # ActivityNet video frames have different base path
    elif img_path.startswith('video_frames/'):
        return f"{REMOTE_BASE_PATH}/ActivityNet-Captions"
    else:
        return REMOTE_BASE_PATH

def collect_image_paths(json_file: str) -> Set[str]:
    """Extract all unique image paths from a JSON file."""
    with open(json_file, 'r') as f:
        data = json.load(f)

    image_paths = set()
    for item in data:
        if 'images' in item and isinstance(item['images'], list):
            for img_path in item['images']:
                image_paths.add(img_path)

    return image_paths

def main():
    # Find all JSON files in eval directory - only process video_benchmark
    json_files = [f for f in Path(EVAL_DIR).glob("*.json") if 'video_benchmark' in f.name]
    print(f"Found {len(json_files)} video benchmark JSON files in {EVAL_DIR}")

    # Collect all unique image paths
    all_images = set()
    for json_file in json_files:
        print(f"\nProcessing: {json_file.name}")
        images = collect_image_paths(str(json_file))
        print(f"  Found {len(images)} unique images")
        all_images.update(images)

    print(f"\n{'='*60}")
    print(f"Total unique images to copy: {len(all_images)}")
    print(f"{'='*60}\n")

    # Group images by directory for efficient copying
    dirs_to_create = set()
    for img_path in all_images:
        parent_dir = os.path.dirname(img_path)
        if parent_dir:
            dirs_to_create.add(parent_dir)

    # Create necessary directories
    print(f"Creating {len(dirs_to_create)} directories...")
    for dir_path in sorted(dirs_to_create):
        local_dir = os.path.join(LOCAL_BASE_PATH, dir_path)
        os.makedirs(local_dir, exist_ok=True)
    print("✓ Directories created\n")

    # Copy images
    success_count = 0
    fail_count = 0
    skip_count = 0

    for idx, img_path in enumerate(sorted(all_images), 1):
        # Determine correct remote base path for this image
        remote_base = get_remote_base_path(img_path)

        # SPIQA paths already include SPIQA_train_val_Images/ prefix
        # So we just append the full path to the base
        remote_path = f"{REMOTE_USER}@{REMOTE_HOST}:{remote_base}/{img_path}"
        local_path = os.path.join(LOCAL_BASE_PATH, img_path)

        # Skip if file already exists
        if os.path.exists(local_path):
            skip_count += 1
            if idx % 100 == 0:
                print(f"[{idx}/{len(all_images)}] Skipped (exists): {img_path}")
            continue

        # Build scp command
        scp_cmd = [
            "scp",
            "-i", SSH_KEY,
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-q",  # Quiet mode
            remote_path,
            local_path
        ]

        try:
            result = subprocess.run(
                scp_cmd,
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 0:
                success_count += 1
                if idx % 100 == 0:
                    print(f"[{idx}/{len(all_images)}] ✓ Copied: {img_path}")
            else:
                fail_count += 1
                print(f"[{idx}/{len(all_images)}] ✗ Failed: {img_path}")
                print(f"  Error: {result.stderr}")

        except subprocess.TimeoutExpired:
            fail_count += 1
            print(f"[{idx}/{len(all_images)}] ✗ Timeout: {img_path}")
        except Exception as e:
            fail_count += 1
            print(f"[{idx}/{len(all_images)}] ✗ Error: {img_path}")
            print(f"  Exception: {str(e)}")

    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total images:    {len(all_images)}")
    print(f"✓ Copied:        {success_count}")
    print(f"○ Skipped:       {skip_count} (already exist)")
    print(f"✗ Failed:        {fail_count}")
    print(f"{'='*60}")

    return fail_count == 0

if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
