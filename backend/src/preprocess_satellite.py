import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep
from tqdm import tqdm

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw" / "satellite"
OUTPUT_DIR = BACKEND_DIR / "data" / "processed" / "satellite"
SHANGHAI_GEOJSON = BACKEND_DIR / "config" / "shanghai.geojson"


def load_boundary(geojson_path):
    with open(geojson_path, encoding="utf-8-sig") as file:
        data = json.load(file)
    return prep(unary_union([shape(feature["geometry"]) for feature in data["features"]]))


def fill_missing_pm25(data):
    if "PM2.5" not in data.columns or not data["PM2.5"].isna().any():
        return data

    matrix = data.pivot_table(index="lat", columns="lon", values="PM2.5", aggfunc="mean")
    values = matrix.to_numpy(copy=True)

    for row, column in zip(*np.where(np.isnan(values))):
        neighborhood = values[
            max(0, row - 1):min(values.shape[0], row + 2),
            max(0, column - 1):min(values.shape[1], column + 2),
        ]
        values[row, column] = np.nanmean(neighborhood)

    filled = pd.DataFrame(values, index=matrix.index, columns=matrix.columns)
    return filled.stack(dropna=False).rename("PM2.5").reset_index()


def process_file(file_path, output_dir, boundary):
    date_match = re.search(r"(\d{8})", file_path.name)
    if not date_match:
        print(f"Skipping file with an unrecognized date: {file_path.name}")
        return

    date = date_match.group(1)
    with xr.open_dataset(file_path) as dataset:
        data = dataset.to_dataframe().reset_index()

    data = data[
        data["lon"].between(120.82, 122.16)
        & data["lat"].between(30.65, 31.86)
    ].copy()
    data = fill_missing_pm25(data)

    inside = [
        boundary.covers(Point(lon, lat))
        for lon, lat in zip(data["lon"], data["lat"])
    ]
    data = data.loc[inside, ["lat", "lon", "PM2.5"]]
    data["date"] = date
    data.to_csv(output_dir / f"satellite_shanghai_pm25_{date}.csv", index=False)


def main():
    files = sorted(RAW_DIR.rglob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No satellite NetCDF files found: {RAW_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    boundary = load_boundary(SHANGHAI_GEOJSON)
    for file_path in tqdm(files, desc="Processing satellite data"):
        process_file(file_path, OUTPUT_DIR, boundary)

    print(f"Satellite processing complete: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
