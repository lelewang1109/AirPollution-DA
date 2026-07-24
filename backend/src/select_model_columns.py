from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
input_path = BACKEND_DIR / "data" / "aligned" / "all_merged.csv"
output_path = BACKEND_DIR / "data" / "model_input.csv"

TARGET_COLUMNS = [
    "lat",
    "lon",
    "date",
    "id",
    "elevation",
    "U(m/s)",
    "V(m/s)",
    "TEMP(K)",
    "RH(%)",
    "PSFC(Pa)",
    "PM2.5_station(ug/m3)",
    "PM2.5_satellite(ug/m3)",
    "PM2.5_diff(ug/m3)",
]


def main():
    data = pd.read_csv(input_path)
    missing = [column for column in TARGET_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    data[TARGET_COLUMNS].to_csv(output_path, index=False)
    print(f"Model input saved: {output_path}")


if __name__ == "__main__":
    main()
