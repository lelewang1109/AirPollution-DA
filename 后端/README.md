# 后端流程与结果说明

后端是离线数据处理和模型分析流程，不包含 Web API。其最终 CSV、GeoJSON、HTML 和 PNG 结果由 Vite 前端直接加载。

## 环境

建议使用 Python 3.9 或 3.10。依赖版本与现有模型的训练环境对齐：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS 若加载 XGBoost 或 LightGBM 时提示缺少 `libomp.dylib`，先执行 `brew install libomp`。

## 运行顺序

已有最终输入数据时，可直接重算预测与前端图表：

```bash
python src/predict.py
python src/generate_visualizations.py
```

从原始数据开始时，将文件按 `data/raw/README.md` 放置后依次运行：

```bash
python src/preprocess_satellite.py
python src/preprocess_station.py
python src/align_data.py
python src/merge_aligned_csv.py
python src/select_model_columns.py
python src/train_models.py
python src/predict.py
python src/generate_visualizations.py
```

## 目录职责

```text
后端/
├── src/
│   ├── preprocess_satellite.py # 卫星 NetCDF 裁剪
│   ├── preprocess_station.py   # 上海站点筛选
│   ├── align_data.py           # 卫星网格与站点对齐
│   ├── merge_aligned_csv.py    # 合并逐日结果
│   ├── select_model_columns.py # 生成模型输入
│   ├── model_architecture.py   # 深度学习模型公共定义
│   ├── train_models.py         # 训练四个基模型和元模型
│   ├── predict.py              # 批量预测
│   └── generate_visualizations.py
├── config/                     # 上海边界和站点配置
├── data/model_input.csv        # 54,775 条最终模型输入
├── models/                     # 预测实际使用的最终模型
└── results/
    ├── frontend/data/          # 前端数据和空间数据
    ├── frontend/visualizations/# 前端分析图表
    ├── metrics/                # 基础统计和模型指标
    ├── training_evaluation/    # 最终训练评估图和测试集预测
    └── result_mapping.csv      # 前端模块与结果文件对应表
```

模型文件含义见 `models/README.md`。原始大体积数据未重复复制；最终模型输入、模型文件和全部展示结果已保留。
