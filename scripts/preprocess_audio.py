
from pathlib import Path
import argparse

import pandas as pd
import soundfile as sf
import librosa
import numpy as np

TARGET_SR = 24000
CHUNK_SECONDS = 6
CHUNK_SAMPLES = TARGET_SR * CHUNK_SECONDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_csv = Path(args.input)
    output_dir = Path(args.output)

    if not input_csv.exists():
        raise FileNotFoundError(input_csv)

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv)

    if df.empty:
        raise ValueError("Input manifest is empty.")

    # Prevent stale files from mixing with this run.
    for old_file in output_dir.glob("*.wav"):
        old_file.unlink()

    old_manifest = output_dir / "manifest.csv"
    if old_manifest.exists():
        old_manifest.unlink()

    records = []

    print(f"Source recordings: {len(df)}")

    for index, row in df.iterrows():
        input_path = Path(row["path"])

        try:
            audio, sr = sf.read(input_path, dtype="float32")

            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            if sr != TARGET_SR:
                audio = librosa.resample(
                    audio,
                    orig_sr=sr,
                    target_sr=TARGET_SR
                )

            audio = np.asarray(audio, dtype=np.float32)

            source_id = input_path.stem
            total_chunks = len(audio) // CHUNK_SAMPLES

            for chunk_index in range(total_chunks):
                start = chunk_index * CHUNK_SAMPLES
                chunk = audio[start:start + CHUNK_SAMPLES]

                output_name = f"{source_id}_{chunk_index}.wav"
                output_path = output_dir / output_name

                sf.write(output_path, chunk, TARGET_SR)

                records.append({
                    "path": str(output_path),
                    "speaker_id": row["speaker_id"],
                    "chapter_id": row["chapter_id"],
                    "source_path": str(input_path),
                    "chunk_index": chunk_index,
                    "sample_rate": TARGET_SR,
                    "duration": CHUNK_SECONDS
                })

        except Exception as error:
            print(f"Error processing {input_path}: {error}")

        if (index + 1) % 500 == 0:
            print(
                f"Processed: {index + 1}/{len(df)} "
                f"| Chunks: {len(records)}"
            )

    manifest = pd.DataFrame(records)
    manifest_path = output_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print("\n========== PREPROCESSING COMPLETE ==========")
    print(f"Source recordings: {len(df)}")
    print(f"Processed chunks: {len(manifest)}")
    print(f"Sample rate: {TARGET_SR} Hz")
    print(f"Chunk duration: {CHUNK_SECONDS} seconds")
    print(f"Output directory: {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
