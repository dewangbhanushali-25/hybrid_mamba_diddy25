
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

from transformers import MimiModel

# ---------------- Configuration ----------------

MODEL_ID = "kyutai/mimi"
MANIFEST = Path("data/processed/validation/manifest.csv")
OUTPUT_DIR = Path("results/teacher_baseline")

NUM_SAMPLES = 100
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "audio").mkdir(exist_ok=True)
(OUTPUT_DIR / "codes").mkdir(exist_ok=True)

# ---------------- Metrics ----------------

def si_sdr(reference, estimate, eps=1e-8):
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()

    alpha = np.dot(estimate, reference) / (
        np.dot(reference, reference) + eps
    )

    target = alpha * reference
    noise = estimate - target

    return 10 * np.log10(
        (np.sum(target ** 2) + eps) /
        (np.sum(noise ** 2) + eps)
    )


def log_spectral_distance(reference, estimate, eps=1e-8):
    x = torch.tensor(reference, dtype=torch.float32)
    y = torch.tensor(estimate, dtype=torch.float32)

    window = torch.hann_window(1024)

    X = torch.stft(
        x, n_fft=1024, hop_length=256,
        window=window, return_complex=True
    )
    Y = torch.stft(
        y, n_fft=1024, hop_length=256,
        window=window, return_complex=True
    )

    log_x = torch.log10(X.abs() + eps)
    log_y = torch.log10(Y.abs() + eps)

    return torch.sqrt(torch.mean((log_x - log_y) ** 2)).item()


# ---------------- Load dataset ----------------

df = pd.read_csv(MANIFEST)

if len(df) < NUM_SAMPLES:
    raise ValueError("Not enough validation chunks.")

# Reproducible fixed subset
df = df.sample(n=NUM_SAMPLES, random_state=SEED)
df = df.reset_index(drop=True)

# ---------------- Load Mimi ----------------

print("Loading Mimi teacher...")

model = MimiModel.from_pretrained(MODEL_ID)
model = model.to(DEVICE)
model.eval()

for parameter in model.parameters():
    parameter.requires_grad_(False)

print("Mimi loaded.")
print("Device:", DEVICE)

# ---------------- Evaluation ----------------

results = []

for index, row in df.iterrows():

    audio, sr = sf.read(row["path"], dtype="float32")

    if sr != 24000:
        raise ValueError(f"Unexpected sample rate: {sr}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    waveform = torch.from_numpy(audio)
    waveform = waveform.unsqueeze(0).unsqueeze(0)
    waveform = waveform.to(DEVICE)

    with torch.inference_mode():
        encoded = model.encode(waveform)
        codes = encoded.audio_codes

        decoded = model.decode(codes)
        reconstruction = decoded.audio_values

    codes_np = codes.cpu().numpy()
    reconstructed = reconstruction.squeeze().cpu().numpy()

    # Save codes
    np.save(
        OUTPUT_DIR / "codes" / f"sample_{index:03d}.npy",
        codes_np
    )

    # Save reconstructed audio
    sf.write(
        OUTPUT_DIR / "audio" / f"sample_{index:03d}.wav",
        reconstructed,
        24000
    )

    # Metrics
    length = min(len(audio), len(reconstructed))
    reference = audio[:length]
    estimate = reconstructed[:length]

    mse = float(np.mean((reference - estimate) ** 2))
    sisdr = float(si_sdr(reference, estimate))
    lsd = float(log_spectral_distance(reference, estimate))

    results.append({
        "sample": index,
        "source_path": row["source_path"],
        "speaker_id": row["speaker_id"],
        "mse": mse,
        "si_sdr_db": sisdr,
        "log_spectral_distance": lsd,
        "code_shape": str(codes_np.shape)
    })

    if (index + 1) % 10 == 0:
        print(f"Evaluated {index + 1}/{NUM_SAMPLES}")

# ---------------- Save metrics ----------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "teacher_baseline.csv",
    index=False
)

print("\n========== BASELINE COMPLETE ==========")
print(results_df[[
    "mse", "si_sdr_db", "log_spectral_distance"
]].mean())

print("Results:", OUTPUT_DIR)
