
import torch
from transformers import MimiModel

MODEL_ID = "kyutai/mimi"

print("Loading Mimi on CPU...")
model = MimiModel.from_pretrained(MODEL_ID)
model.eval()

print("\n========== MODEL CONFIG ==========")
cfg = model.config

for key in [
    "sampling_rate",
    "audio_channels",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "frame_rate",
]:
    print(f"{key}: {getattr(cfg, key, 'Not available')}")

print("\n========== TRANSFORMER MODULES ==========")

for name, module in model.named_modules():
    name_lower = name.lower()

    if any(term in name_lower for term in [
        "transformer",
        "self_attn",
        "attention",
    ]):
        print(f"{name:<65} {type(module).__name__}")

print("\n========== MODEL PARAMETERS ==========")
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")
print(f"Total parameters (M): {total / 1e6:.2f}")

print("\n========== TOP-LEVEL MODULES ==========")
for name, module in model.named_children():
    print(f"{name:<35} {type(module).__name__}")

print("\nInspection complete.")

