import re
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw" / "station"
OUTPUT_DIR = BACKEND_DIR / "data" / "processed" / "station"
STATION_INFO_PATH = BACKEND_DIR / "config" / "shanghai_chinavis_station_info.xlsx"
DATE_PATTERN = re.compile(r"CN-Reanalysis-daily-(\d{8})00\.csv$")


def process_file(file_path, station_info):
    match = DATE_PATTERN.search(file_path.name)
    if not match:
        return False

    data = pd.read_csv(file_path)
    data.columns = data.columns.str.strip()
    data = data.loc[:, ~data.columns.str.startswith("Unnamed")]
    data["date"] = match.group(1)

    merged = data.merge(station_info, on=["lat", "lon"], how="inner")
    if merged.empty:
        print(f"跳过无上海站点记录的文件：{file_path.name}")
        return False

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"chinavis_shanghai_{match.group(1)}.csv"
    merged.to_csv(output_path, index=False)
    print(f"已输出 {len(merged)} 条站点记录：{output_path}")
    return True


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"原始站点数据目录不存在：{RAW_DIR}")

    station_info = pd.read_excel(STATION_INFO_PATH)
    files = sorted(RAW_DIR.rglob("CN-Reanalysis-daily-*.csv"))
    if not files:
        raise FileNotFoundError(f"未找到站点 CSV：{RAW_DIR}")

    completed = sum(process_file(file_path, station_info) for file_path in files)
    print(f"站点预处理完成：{completed}/{len(files)} 个文件生成结果。")


if __name__ == "__main__":
    main()
