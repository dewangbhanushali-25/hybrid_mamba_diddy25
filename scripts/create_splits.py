
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

MANIFEST = Path("data/splits/manifest.csv")
OUT = Path("data/splits")
SEED = 42

df = pd.read_csv(MANIFEST)

# Split by speaker, not individual audio files.
speakers = df["speaker_id"].unique()

train_speakers, temp_speakers = train_test_split(
    speakers, test_size=0.20, random_state=SEED
)

val_speakers, test_speakers = train_test_split(
    temp_speakers, test_size=0.50, random_state=SEED
)

splits = {
    "train": train_speakers,
    "validation": val_speakers,
    "test": test_speakers
}

for name, selected in splits.items():
    subset = df[df["speaker_id"].isin(selected)].copy()
    subset.to_csv(OUT / f"{name}.csv", index=False)

    print(
        f"{name}: {len(subset)} files | "
        f"{subset['speaker_id'].nunique()} speakers | "
        f"{subset['duration'].sum()/3600:.2f} hours"
    )

# Verify no speaker leakage.
assert set(train_speakers).isdisjoint(val_speakers)
assert set(train_speakers).isdisjoint(test_speakers)
assert set(val_speakers).isdisjoint(test_speakers)

print("\nSpeaker-disjoint split verified.")
