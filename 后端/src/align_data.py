from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
STATION_DIR = BACKEND_DIR / "data" / "processed" / "station"
SATELLITE_DIR = BACKEND_DIR / "data" / "processed" / "satellite"
OUTPUT_DIR = BACKEND_DIR / "data" / "aligned"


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
        print(f"跳过 {date}：缺少卫星结果。")
        return False

    station = pd.read_csv(station_path)
    satellite = pd.read_csv(satellite_path)
    station["PM2.5_satellite(微克每立方米)"] = [
        surrounding_pm25(row.lat, row.lon, satellite)
        for row in station[["lat", "lon"]].itertuples(index=False)
    ]
    station = station.rename(
        columns={"PM2.5(微克每立方米)": "PM2.5_station(微克每立方米)"}
    )
    station["PM2.5_diff(微克每立方米)"] = (
        station["PM2.5_station(微克每立方米)"]
        - station["PM2.5_satellite(微克每立方米)"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"merged_{date}.csv"
    station.to_csv(output_path, index=False)
    print(f"已完成 {date}：{output_path}")
    return True


def main():
    files = sorted(STATION_DIR.glob("chinavis_shanghai_*.csv"))
    if not files:
        raise FileNotFoundError(f"未找到站点预处理结果：{STATION_DIR}")

    completed = sum(process_file(file_path) for file_path in files)
    print(f"数据对齐完成：{completed}/{len(files)} 个日期生成结果。")


if __name__ == "__main__":
    main()
