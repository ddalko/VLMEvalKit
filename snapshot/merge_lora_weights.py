import os
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_utils import load_sharded_checkpoint
from peft import LoraConfig, get_peft_model

# ==========================================
# 1. SETUP PATHS & ARGS (CHANGE THESE)
# ==========================================
BASE_MODEL_PATH = "OpenGVLab/InternVL3_5-38B-Pretrained"
# CHECKPOINT_PATH = "/workspace/snapshot/260222_38b_LoRA_sft_crit_mantis/checkpoint-1200"
# CHECKPOINT_PATH = f"/workspace/snapshot/260223_38b_LoRA_sft_crit_mantis/checkpoint-1100"
CHECKPOINT_PATH = f"/workspace/snapshot/260224_38b_LoRA_sft_crit_mantis_only_en/checkpoint-300"
OUTPUT_PATH = f"{CHECKPOINT_PATH}-merged-gemini"

class Args:
    use_backbone_lora = 32
    use_llm_lora = 32

args = Args()

# ==========================================
# 2. YOUR CUSTOM WRAPPERS (Pasted exactly from your code)
# ==========================================
def manual_wrap_backbone_lora(model, args):
    if getattr(args, "use_backbone_lora", 0) and args.use_backbone_lora > 0:
        vision_target_modules = ["qkv", "proj", "fc1", "fc2"]
        vision_config = LoraConfig(
            r=args.use_backbone_lora,
            lora_alpha=2 * args.use_backbone_lora,
            target_modules=vision_target_modules,
            lora_dropout=0.05,
            bias="none",
        )
        if hasattr(model, "vision_model"):
            model.vision_model = get_peft_model(model.vision_model, vision_config)
            model.config.use_backbone_lora = args.use_backbone_lora
    return model

def manual_wrap_llm_lora(model, args):
    if getattr(args, "use_llm_lora", 0) and args.use_llm_lora > 0:
        llm_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        llm_config = LoraConfig(
            r=args.use_llm_lora,
            lora_alpha=2 * args.use_llm_lora,
            target_modules=llm_target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        if hasattr(model, "language_model"):
            model.language_model = get_peft_model(model.language_model, llm_config)
            model.config.use_llm_lora = args.use_llm_lora
    return model

# ==========================================
# 3. THE MERGE PROCESS
# ==========================================
print("Step 1: Loading Base Model in BF16...")
model = AutoModel.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
    device_map="cpu",
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)

print("Step 2: Re-applying custom LoRA wrappers to build the graph...")
model = manual_wrap_backbone_lora(model, args)
model = manual_wrap_llm_lora(model, args)

print(f"Step 3: Loading full trained weights from {CHECKPOINT_PATH}...")
# This HF utility automatically finds all the safetensors shards in your checkpoint
# folder and maps them directly into our wrapped model!
# It will load your newly trained lm_head, mlp1, AND the LoRA matrices all at once.
load_sharded_checkpoint(model, CHECKPOINT_PATH, strict=False)

print("Step 4: Merging LoRA matrices into the base weights...")
if hasattr(model, "vision_model") and hasattr(model.vision_model, "merge_and_unload"):
    print(" - Squashing Vision LoRA...")
    model.vision_model = model.vision_model.merge_and_unload()

if hasattr(model, "language_model") and hasattr(model.language_model, "merge_and_unload"):
    print(" - Squashing Language LoRA...")
    model.language_model = model.language_model.merge_and_unload()

print(f"Step 5: Saving the finalized, standalone model to {OUTPUT_PATH}...")
model.save_pretrained(OUTPUT_PATH)
tokenizer.save_pretrained(OUTPUT_PATH)

print("🎉 Success! The model is merged and ready for vLLM.")