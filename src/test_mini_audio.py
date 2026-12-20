
import torch
import soundfile as sf
import pandas as pd
from transformers import MimiModel

MODEL_ID = "kyutai/mimi"
MANIFEST = "data/processed/train/manifest.csv"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load one processed audio chunk
df = pd.read_csv(MANIFEST)
audio_path = df.iloc[0]["path"]

audio, sr = sf.read(audio_path, dtype="float32")

assert sr == 24000, f"Expected 24000 Hz, got {sr}"
assert audio.ndim == 1, f"Expected mono audio, got shape {audio.shape}"

wav = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
wav = wav.to(device)

# Load Mimi
print("Loading Mimi...")
model = MimiModel.from_pretrained(MODEL_ID)
model = model.to(device).eval()

# Encode and decode
with torch.inference_mode():
    encoded = model.encode(wav)
    codes = encoded.audio_codes

    decoded = model.decode(codes)
    reconstruction = decoded.audio_values

print("\n========== BASELINE RESULTS ==========")
print("Audio path:", audio_path)
print("Input shape:", tuple(wav.shape))
print("Input sample rate:", sr)
print("Codes shape:", tuple(codes.shape))
print("Reconstruction shape:", tuple(reconstruction.shape))
print("Input duration:", wav.shape[-1] / sr, "seconds")
print("Reconstruction duration:", reconstruction.shape[-1] / sr, "seconds")
print("Input peak:", wav.abs().max().item())
print("Reconstruction peak:", reconstruction.abs().max().item())
print("Reconstruction finite:", torch.isfinite(reconstruction).all().item())

sf.write(
    "results/audio/mimi_baseline.wav",
    reconstruction.squeeze().cpu().numpy(),
    sr
)

print("\nSaved: results/audio/mimi_baseline.wav")
