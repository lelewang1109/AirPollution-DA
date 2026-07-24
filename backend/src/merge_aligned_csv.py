from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
aligned_dir = BACKEND_DIR / "data" / "aligned"
output_path = aligned_dir / "all_merged.csv"


def main():
    files = sorted(aligned_dir.glob("merged_*.csv"))
    if not files:
        raise FileNotFoundError(f"No daily alignment results found: {aligned_dir}/merged_*.csv")

    frames = []
    for file_path in files:
        data = pd.read_csv(file_path)
        if "date" not in data.columns:
            print(f"Skipping file without a date column: {file_path.name}")
            continue
        frames.append(data)

    if not frames:
        raise ValueError("No valid alignment data is available to merge.")

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"], format="%Y%m%d", errors="coerce")
    combined = combined.dropna(subset=["date"]).sort_values("date")
    combined.to_csv(output_path, index=False)
    print(f"Merged {len(files)} files into {len(combined)} records: {output_path}")


if __name__ == "__main__":
    main()
