#!/usr/bin/env python3
"""
Prepare checkpoint for transfer to another server.
This script:
1. Checks what files are missing for proper loading
2. Copies necessary configuration files from base model
3. Creates adapter_config.json for PEFT auto-detection
4. Generates a list of all files to transfer
"""

import json
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

def find_base_model_cache() -> Path:
    """Find the base model in HuggingFace cache."""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    base_model_dirs = list(cache_dir.glob("models--OpenGVLab--InternVL3_5-38B-Pretrained"))

    if not base_model_dirs:
        raise FileNotFoundError(
            "Base model not found in HuggingFace cache. "
            "Please ensure OpenGVLab/InternVL3_5-38B-Pretrained is downloaded."
        )

    # Get the snapshot directory
    snapshots_dir = base_model_dirs[0] / "snapshots"
    snapshot = list(snapshots_dir.iterdir())[0]
    return snapshot


def check_missing_files(checkpoint_dir: Path) -> Tuple[List[str], List[str]]:
    """Check which files are missing from checkpoint."""

    required_py_files = [
        "configuration_internvl_chat.py",
        "modeling_internvl_chat.py",
        "configuration_intern_vit.py",
        "modeling_intern_vit.py",
        "conversation.py"
    ]

    required_json_files = [
        "config.json",
        "adapter_config.json",  # This is what we'll create
    ]

    missing_py = []
    missing_json = []

    for py_file in required_py_files:
        if not (checkpoint_dir / py_file).exists():
            missing_py.append(py_file)

    for json_file in required_json_files:
        if not (checkpoint_dir / json_file).exists():
            missing_json.append(json_file)

    return missing_py, missing_json


def copy_missing_files(checkpoint_dir: Path, base_model_dir: Path, missing_files: List[str]):
    """Copy missing files from base model to checkpoint."""

    copied = []
    failed = []

    for filename in missing_files:
        src = base_model_dir / filename
        dst = checkpoint_dir / filename

        if src.exists():
            shutil.copy2(src, dst)
            copied.append(filename)
            print(f"   ✅ Copied: {filename}")
        else:
            failed.append(filename)
            print(f"   ❌ Not found in base model: {filename}")

    return copied, failed


def create_adapter_config(checkpoint_dir: Path):
    """Create adapter_config.json for PEFT auto-detection."""

    # Load existing config to get LoRA parameters
    with open(checkpoint_dir / "config.json") as f:
        config = json.load(f)

    r = config.get('use_llm_lora', 128)
    lora_alpha = config.get('lora_alpha', 2 * r)

    adapter_config = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": "OpenGVLab/InternVL3_5-38B-Pretrained",
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": False,
        "r": r,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.05,
        "fan_in_fan_out": False,
        "bias": "none",
        "use_rslora": False,
        "modules_to_save": None,
        "init_lora_weights": True,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "loftq_config": {}
    }

    adapter_config_path = checkpoint_dir / "adapter_config.json"
    with open(adapter_config_path, 'w') as f:
        json.dump(adapter_config, f, indent=2)

    print(f"   ✅ Created: adapter_config.json (r={r}, alpha={lora_alpha})")
    return adapter_config_path


def list_transfer_files(checkpoint_dir: Path) -> List[Path]:
    """List all files that need to be transferred."""

    # Essential files for loading
    essential_patterns = [
        "*.py",           # All Python config/modeling files
        "*.json",         # All config files
        "*.safetensors",  # Model weights
        "*.txt",          # merges.txt for tokenizer
        "*.jinja",        # chat_template.jinja
    ]

    files_to_transfer = []
    for pattern in essential_patterns:
        files_to_transfer.extend(checkpoint_dir.glob(pattern))

    # Sort by name for better readability
    files_to_transfer.sort(key=lambda x: x.name)

    return files_to_transfer


def generate_transfer_script(checkpoint_dir: Path, files: List[Path], output_script: Path):
    """Generate a shell script for transferring files."""

    script_content = f"""#!/bin/bash
# Auto-generated transfer script
# Generated on: {Path(__file__).name}

SOURCE_DIR="{checkpoint_dir}"
DEST_SERVER="user@remote-server"  # MODIFY THIS
DEST_DIR="/path/to/destination"    # MODIFY THIS

echo "=========================================="
echo "Checkpoint Transfer Script"
echo "=========================================="
echo "Source: $SOURCE_DIR"
echo "Destination: $DEST_SERVER:$DEST_DIR"
echo ""

# Create destination directory
echo "[1/3] Creating destination directory..."
ssh $DEST_SERVER "mkdir -p $DEST_DIR"

# Transfer files using rsync (recommended for large files)
echo "[2/3] Transferring files..."
rsync -avzP \\
    --include='*.safetensors' \\
    --include='*.json' \\
    --include='*.py' \\
    --include='*.txt' \\
    --include='*.jinja' \\
    --exclude='global_step*/' \\
    --exclude='rng_state_*.pth' \\
    --exclude='optimizer.pt' \\
    --exclude='scheduler.pt' \\
    --exclude='trainer_state.json' \\
    "$SOURCE_DIR/" \\
    "$DEST_SERVER:$DEST_DIR/"

echo "[3/3] Verifying transfer..."
ssh $DEST_SERVER "ls -lh $DEST_DIR/*.py $DEST_DIR/*.json"

echo ""
echo "=========================================="
echo "✅ Transfer complete!"
echo "=========================================="
echo ""
echo "On the remote server, you can load the checkpoint with:"
echo ""
echo "from transformers import AutoModel"
echo "model = AutoModel.from_pretrained("
echo "    '$DEST_DIR',"
echo "    trust_remote_code=True,"
echo "    torch_dtype='auto',"
echo "    device_map='auto'"
echo ")"
echo ""
echo "The model will auto-detect and load LoRA adapters!"
echo "=========================================="
"""

    with open(output_script, 'w') as f:
        f.write(script_content)

    # Make executable
    output_script.chmod(0o755)

    print(f"\n   ✅ Generated transfer script: {output_script}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python prepare_checkpoint_for_transfer.py <checkpoint_dir>")
        print("\nExample:")
        print("  python prepare_checkpoint_for_transfer.py work_dirs/.../checkpoint-4000")
        sys.exit(1)

    checkpoint_dir = Path(sys.argv[1])

    if not checkpoint_dir.exists():
        print(f"❌ Error: Checkpoint directory not found: {checkpoint_dir}")
        sys.exit(1)

    print("="*80)
    print("Preparing Checkpoint for Transfer")
    print("="*80)
    print(f"Checkpoint: {checkpoint_dir}")
    print()

    # Step 1: Check missing files
    print("[1/4] Checking for missing files...")
    missing_py, missing_json = check_missing_files(checkpoint_dir)

    if missing_py:
        print(f"   ⚠️  Missing Python files: {', '.join(missing_py)}")
    else:
        print("   ✅ All Python configuration files present")

    if 'adapter_config.json' in missing_json:
        print("   ⚠️  Missing: adapter_config.json (will create)")
        missing_json.remove('adapter_config.json')

    if missing_json:
        print(f"   ⚠️  Missing JSON files: {', '.join(missing_json)}")

    # Step 2: Copy missing files from base model
    if missing_py:
        print("\n[2/4] Copying missing files from base model...")
        try:
            base_model_dir = find_base_model_cache()
            print(f"   Found base model at: {base_model_dir}")
            copied, failed = copy_missing_files(checkpoint_dir, base_model_dir, missing_py)

            if failed:
                print(f"\n   ⚠️  Warning: Could not copy {len(failed)} files: {', '.join(failed)}")
        except FileNotFoundError as e:
            print(f"   ❌ Error: {e}")
            print("   Please manually copy the following files:")
            for f in missing_py:
                print(f"      - {f}")
    else:
        print("\n[2/4] No files to copy (all present)")

    # Step 3: Create adapter_config.json
    print("\n[3/4] Creating adapter_config.json...")
    adapter_config_path = checkpoint_dir / "adapter_config.json"
    if adapter_config_path.exists():
        print("   ℹ️  adapter_config.json already exists (skipping)")
    else:
        create_adapter_config(checkpoint_dir)

    # Step 4: List files and generate transfer script
    print("\n[4/4] Generating transfer information...")
    files = list_transfer_files(checkpoint_dir)

    total_size = sum(f.stat().st_size for f in files if f.is_file())
    print(f"   Total files to transfer: {len(files)}")
    print(f"   Total size: {total_size / (1024**3):.2f} GB")

    # Generate transfer script
    transfer_script = checkpoint_dir.parent / f"transfer_{checkpoint_dir.name}.sh"
    generate_transfer_script(checkpoint_dir, files, transfer_script)

    # Generate file list
    file_list = checkpoint_dir.parent / f"{checkpoint_dir.name}_files.txt"
    with open(file_list, 'w') as f:
        f.write(f"# Files in {checkpoint_dir.name}\n")
        f.write(f"# Total: {len(files)} files, {total_size / (1024**3):.2f} GB\n\n")
        for file in files:
            size_mb = file.stat().st_size / (1024**2)
            f.write(f"{file.name:<50} {size_mb:>10.2f} MB\n")

    print(f"   ✅ Generated file list: {file_list}")

    print("\n" + "="*80)
    print("✅ Checkpoint is ready for transfer!")
    print("="*80)
    print("\nNext steps:")
    print(f"1. Review the transfer script: {transfer_script}")
    print("2. Edit DEST_SERVER and DEST_DIR in the script")
    print(f"3. Run: {transfer_script}")
    print("\nOr manually transfer these files:")
    print(f"   - All *.safetensors (model weights)")
    print(f"   - All *.json (configs)")
    print(f"   - All *.py (model code)")
    print(f"   - merges.txt, vocab.json (tokenizer)")
    print(f"   - chat_template.jinja")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
