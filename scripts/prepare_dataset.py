
from pathlib import Path
import soundfile as sf
import pandas as pd
from tqdm import tqdm

ROOT = Path("data/raw/train-clean-100/LibriSpeech/train-clean-100")
OUTPUT = Path("data/splits")
OUTPUT.mkdir(parents=True, exist_ok=True)

records = []

files = sorted(ROOT.rglob("*.flac"))

for path in tqdm(files, desc="Scanning audio"):
    try:
        info = sf.info(str(path))

        speaker_id = path.parent.parent.name
        chapter_id = path.parent.name

        records.append({
            "path": str(path),
            "speaker_id": speaker_id,
            "chapter_id": chapter_id,
            "sample_rate": info.samplerate,
            "duration": info.duration,
            "channels": info.channels,
            "frames": info.frames
        })

    except Exception as e:
        print(f"Error: {path} -> {e}")

df = pd.DataFrame(records)

df.to_csv(OUTPUT / "manifest.csv", index=False)

print("\nDataset summary")
print("----------------")
print("Audio files:", len(df))
print("Speakers:", df["speaker_id"].nunique())
print("Total hours:", round(df["duration"].sum() / 3600, 2))
print("Sample rates:", df["sample_rate"].value_counts().to_dict())
print("Channels:", df["channels"].value_counts().to_dict())
print("Manifest:", OUTPUT / "manifest.csv")
