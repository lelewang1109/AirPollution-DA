# Backend 训练流程与结果说明

后端是以 `flow_0430` 为基线整理的离线模型训练与分析流程，不包含 Web API。它负责原始数据预处理、多源数据对齐、集成模型训练、批量预测和可视化结果生成；最终 CSV、GeoJSON、HTML 和 PNG 由 Vite 前端直接加载。原始脚本与当前代码的逐项关系见 [`FLOW_0430_MAPPING.md`](FLOW_0430_MAPPING.md)。

## 环境

建议使用 Python 3.9 或 3.10。依赖版本与现有模型的训练环境对齐：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS 若加载 XGBoost 或 LightGBM 时提示缺少 `libomp.dylib`，先执行 `brew install libomp`。

## 运行顺序

仓库已带有 `data/model_input.csv`、训练完成的模型和前端结果。只重新训练模型时：

```bash
python src/train_models.py
```

完整训练会执行传统模型参数搜索和深度学习参数搜索，耗时较长。可以按机器性能调整搜索规模，或跳过 SHAP：

```bash
python src/train_models.py \
  --search-iterations 5 \
  --dl-trials 3 \
  --max-epochs 100 \
  --skip-feature-importance
```

训练产物统一写入 `models/`，并生成 `model_manifest.json` 固化模型特征契约。查看全部选项可运行 `python src/train_models.py --help`。

已有模型时，可直接重算预测与前端图表：

```bash
python src/predict.py
python src/generate_visualizations.py
```

也可以使用阶段入口：

```bash
python src/run_pipeline.py publish
```

从原始数据开始时，将文件按 [`data/raw/README.md`](data/raw/README.md) 放置后执行：

```bash
python src/run_pipeline.py all
```

其中 `prepare`、`train`、`publish` 也可分别运行。执行 `python src/run_pipeline.py all --dry-run` 可以只查看完整顺序。训练、预测脚本均支持自定义输入和输出路径。

## 目录职责

```text
backend/
├── src/
│   ├── preprocess_satellite.py # 卫星 NetCDF 裁剪
│   ├── preprocess_station.py   # 上海站点筛选
│   ├── align_data.py           # 卫星网格与站点对齐
│   ├── merge_aligned_csv.py    # 合并逐日结果
│   ├── select_model_columns.py # 生成模型输入
│   ├── model_architecture.py   # 深度学习模型公共定义
│   ├── model_config.py         # 训练/预测共用特征与模型契约
│   ├── model_preprocessing.py  # 训练/预测共用预处理
│   ├── train_models.py         # 训练四个基模型和元模型
│   ├── predict.py              # 批量预测
│   ├── generate_visualizations.py
│   └── run_pipeline.py         # 分阶段流程入口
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

模型文件含义见 [`models/README.md`](models/README.md)。原始大体积数据未重复复制；最终模型输入、模型文件和全部展示结果已保留。

## 最小验证

```bash
python -m unittest discover -s tests -v
python src/predict.py --output /tmp/airpollution_predictions.csv
```

第一条验证模型契约、公共预处理和深度学习结构；第二条加载全部已训练模型并运行真实批量预测。
