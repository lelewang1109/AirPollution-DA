from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
STATION_DIR = BACKEND_DIR / "data" / "processed" / "station"
SATELLITE_DIR = BACKEND_DIR / "data" / "processed" / "satellite"
OUTPUT_DIR = BACKEND_DIR / "data" / "aligned"
STATION_PM25 = "PM2.5_station(ug/m3)"
SATELLITE_PM25 = "PM2.5_satellite(ug/m3)"
PM25_DIFFERENCE = "PM2.5_diff(ug/m3)"
LEGACY_STATION_PM25 = "PM2.5(\u5fae\u514b\u6bcf\u7acb\u65b9\u7c73)"


def surrounding_pm25(lat, lon, satellite):
    lats = sorted(satellite["lat"].unique(), reverse=True)
    lons = sorted(satellite["lon"].unique())
    if not lats or not lons:
        return None

    lat_index = next((index for index, value in enumerate(lats) if value < lat), len(lats))
    lon_index = next((index for index, value in enumerate(lons) if value > lon), len(lons))
    lat_index = max(0, lat_index - 1)
    lon_index = max(0, lon_index - 1)

    target_lats = lats[lat_index : lat_index + 2]
    target_lons = lons[lon_index : lon_index + 2]
    values = satellite[
        satellite["lat"].isin(target_lats) & satellite["lon"].isin(target_lons)
    ]["PM2.5"].dropna()
    return values.mean() if not values.empty else None


def process_file(station_path):
    date = station_path.stem.removeprefix("chinavis_shanghai_")
    satellite_path = SATELLITE_DIR / f"satellite_shanghai_pm25_{date}.csv"
    if not satellite_path.exists():
        print(f"Skipping {date}: satellite results are missing.")
        return False

    station = pd.read_csv(station_path)
    satellite = pd.read_csv(satellite_path)
    station[SATELLITE_PM25] = [
        surrounding_pm25(row.lat, row.lon, satellite)
        for row in station[["lat", "lon"]].itertuples(index=False)
    ]
    station = station.rename(columns={LEGACY_STATION_PM25: STATION_PM25})
    station[PM25_DIFFERENCE] = station[STATION_PM25] - station[SATELLITE_PM25]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"merged_{date}.csv"
    station.to_csv(output_path, index=False)
    print(f"Completed {date}: {output_path}")
    return True


def main():
    files = sorted(STATION_DIR.glob("chinavis_shanghai_*.csv"))
    if not files:
        raise FileNotFoundError(f"No preprocessed station results found: {STATION_DIR}")

    completed = sum(process_file(file_path) for file_path in files)
    print(f"Data alignment complete: generated results for {completed}/{len(files)} dates.")


if __name__ == "__main__":
    main()
