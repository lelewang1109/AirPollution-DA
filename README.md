# AirPollution-DA

AirPollution-DA 是一个面向 PM2.5 多源数据对齐、偏差预测和可视分析的完整项目。项目包含数据预处理、模型训练、批量预测、统计图表生成和 Vite 前端展示。

## 获取项目

模型文件由 Git LFS 管理，首次克隆前请先安装 Git LFS：

```bash
git lfs install
git clone https://github.com/lelewang1109/AirPollution-DA.git
cd AirPollution-DA
```

## 项目结构

```text
AirPollution-DA/
├── frontend/                         # Vite 前端
│   ├── src/
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── backend/                          # 数据处理、训练、预测和结果
    ├── src/
    ├── tests/
    ├── config/
    ├── data/
    ├── models/
    ├── results/
    └── requirements.txt
```

## 运行前端

需要 Node.js 20.19+ 或 22.12+：

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

如需显示 Mapbox 地图，请在 `frontend/.env` 中设置：

```text
VITE_MAPBOX_TOKEN=your_mapbox_public_access_token
```

生产构建使用 `npm run build`。Vite 会直接读取 `backend/results/frontend/` 中的数据和可视化结果。

## 后端环境

建议使用 Python 3.9 或 3.10：

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS 若加载 XGBoost 或 LightGBM 时提示缺少 `libomp.dylib`，请先运行 `brew install libomp`。

## 数据与模型流程

仓库已包含模型输入、训练完成的模型和前端结果。重新训练并发布结果时：

```bash
cd backend
python src/train_models.py
python src/predict.py
python src/generate_visualizations.py
```

也可以分阶段运行：

```bash
python src/run_pipeline.py prepare
python src/run_pipeline.py train
python src/run_pipeline.py publish
```

执行 `python src/run_pipeline.py all` 会依次运行全部流程；添加 `--dry-run` 可只查看执行顺序。

原始大体积数据不进入 Git。从原始数据开始处理时，请使用以下目录：

```text
backend/data/raw/
├── satellite/  # NetCDF 文件，文件名中包含 YYYYMMDD
└── station/    # CN-Reanalysis-daily-YYYYMMDD00.csv，可包含子目录
```

卫星数据至少包含 `lat`、`lon`、`PM2.5`；站点数据至少包含 `lat`、`lon`、`U(m/s)`、`V(m/s)`、`TEMP(K)`、`RH(%)`、`PSFC(Pa)` 和 `PM2.5(微克每立方米)`。

训练使用 7 个输入特征，分别构建 XGBoost、LightGBM、随机森林和深度学习模型，再通过 Ridge 回归融合。训练产物统一保存在 `backend/models/`，预测结果写入 `backend/results/frontend/data/final_predictions.csv`。

## 验证

```bash
cd backend
python -m unittest discover -s tests -v
python src/predict.py --output /tmp/airpollution_predictions.csv

cd ../frontend
npm audit
npm run build
```
