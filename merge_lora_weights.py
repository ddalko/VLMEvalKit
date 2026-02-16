"""
Merge LoRA weights into base model weights for InternVL checkpoint
"""
import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer
import os

def merge_lora_checkpoint(checkpoint_path, output_path):
    """
    Merge LoRA adapter weights with base weights and save as a standard checkpoint

    Args:
        checkpoint_path: Path to LoRA checkpoint (contains adapter_config.json)
        output_path: Path to save merged checkpoint
    """
    print(f"Loading checkpoint from: {checkpoint_path}")

    # Check if adapter_config.json exists
    adapter_config = os.path.join(checkpoint_path, "adapter_config.json")
    if not os.path.exists(adapter_config):
        raise ValueError(f"No adapter_config.json found in {checkpoint_path}")

    # Read adapter config to get base model
    import json
    with open(adapter_config, 'r') as f:
        config = json.load(f)

    base_model_name = config.get('base_model_name_or_path')
    print(f"Base model: {base_model_name}")

    # Load base model
    print("Loading base model...")
    model = AutoModel.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="cpu"  # Load on CPU first to save GPU memory
    )

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        trust_remote_code=True
    )

    # Load LoRA adapter weights manually (bypass HuggingFace validation)
    print("Loading LoRA adapter weights...")
    from peft import get_peft_model, LoraConfig
    from safetensors import safe_open
    import glob

    # Read LoRA config
    with open(adapter_config, 'r') as f:
        lora_config_dict = json.load(f)

    # Separate configs for vision and language models
    vision_target_modules = ["qkv", "proj", "fc1", "fc2"]
    llm_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    lora_r = lora_config_dict['r']
    lora_alpha = lora_config_dict['lora_alpha']
    lora_dropout = lora_config_dict.get('lora_dropout', 0.05)

    # Apply LoRA to vision_model
    print("Wrapping vision_model with LoRA...")
    vision_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=vision_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
    )
    model.vision_model = get_peft_model(model.vision_model, vision_config)

    # Apply LoRA to language_model
    print("Wrapping language_model with LoRA...")
    llm_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=llm_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.language_model = get_peft_model(model.language_model, llm_config)

    # Load adapter weights from safetensors files
    print("Loading adapter weights from safetensors...")
    adapter_weights = {}
    safetensor_files = sorted(glob.glob(os.path.join(checkpoint_path, "model-*.safetensors")))

    for i, safetensor_file in enumerate(safetensor_files, 1):
        print(f"  Loading shard {i}/{len(safetensor_files)}: {os.path.basename(safetensor_file)}")
        with safe_open(safetensor_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                adapter_weights[key] = f.get_tensor(key)

    # Load weights into model
    print("Loading weights into model...")
    missing_keys, unexpected_keys = model.load_state_dict(adapter_weights, strict=False)

    if missing_keys:
        print(f"  Info: {len(missing_keys)} missing keys (base model weights already loaded)")
    if unexpected_keys:
        print(f"  Warning: {len(unexpected_keys)} unexpected keys")

    # Merge LoRA weights into base model for both vision and language models
    print("Merging LoRA weights into vision_model...")
    model.vision_model = model.vision_model.merge_and_unload()

    print("Merging LoRA weights into language_model...")
    model.language_model = model.language_model.merge_and_unload()

    # Save merged model
    print(f"Saving merged model to: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(
        output_path,
        safe_serialization=True,
        max_shard_size="5GB"
    )
    tokenizer.save_pretrained(output_path)

    print("✓ Merge complete!")
    print(f"Merged checkpoint saved to: {output_path}")
    return output_path

if __name__ == "__main__":
    checkpoint = "/workspace/snapshot/260210_38b_LoRA_sft_stage2_only_full/checkpoint-2000"
    output = "/workspace/snapshot/260210_38b_LoRA_sft_stage2_only_full/checkpoint-2000-merged"

    merge_lora_checkpoint(checkpoint, output)
