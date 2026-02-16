"""
Test script to verify LoRA checkpoint loading
"""
import torch
from transformers import AutoTokenizer, AutoModel
import sys
sys.path.insert(0, '/workspace/eval_crit')

from vlm.internvl import InternVL

print("=" * 60)
print("Testing LoRA checkpoint loading")
print("=" * 60)

model_path = "/workspace/snapshot/260210_38b_LoRA_sft_stage2_only_full/checkpoint-2000-merged"

try:
    print(f"\n[TEST] Loading LoRA checkpoint: {model_path}\n")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        load_in_8bit=False,
        trust_remote_code=True,
        low_cpu_mem_usage=False,  # Changed to False for faster loading
        device_map="auto").eval()
    print("\n✓ SUCCESS: LoRA model loaded correctly!")
    print(f"✓ Model type: {type(model.model)}")
    print(f"✓ Model device: {next(model.model.parameters()).device}")
    print(f"✓ Model dtype: {next(model.model.parameters()).dtype}")
    
except Exception as e:
    print(f"\n✗ FAILED: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("All tests passed!")
print("=" * 60)
