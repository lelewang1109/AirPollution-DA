# 原始数据放置说明

原始大体积数据不进入 Git。若需从头生成 `data/model_input.csv`，请按下面的目录放置文件：

```text
data/raw/
├── satellite/  # 卫星逐日或分批 NetCDF，文件名中须含 YYYYMMDD
└── station/    # CN-Reanalysis-daily-YYYYMMDD00.csv，可按年份建子目录
```

卫星 NetCDF 至少需要 `lat`、`lon`、`PM2.5` 三个变量。站点 CSV 至少需要
`lat`、`lon`、`U(m/s)`、`V(m/s)`、`TEMP(K)`、`RH(%)`、`PSFC(Pa)` 和
`PM2.5(微克每立方米)` 字段。上海站点的 `id` 与 `elevation` 由
`config/shanghai_chinavis_station_info.xlsx` 合并得到。

准备好数据后，在 `backend/` 下执行：

```bash
python src/run_pipeline.py prepare
```

该阶段依次完成上海区域裁剪、站点筛选、空间对齐、逐日结果合并和模型字段筛选。
