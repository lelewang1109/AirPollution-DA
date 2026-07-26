# AirPollution-DA

AirPollution-DA is an end-to-end project for multi-source PM2.5 data alignment, bias prediction, and visual analytics. It includes data preprocessing, model training, batch prediction, statistical chart generation, and a Vite-based frontend.

## Clone the repository

Model files are managed with Git LFS. Install Git LFS before cloning the repository for the first time:

```bash
git lfs install
git clone https://github.com/lelewang1109/AirPollution-DA.git
cd AirPollution-DA
```

## Project structure

```text
AirPollution-DA/
├── frontend/                         # Vite frontend
│   ├── src/
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── backend/                          # Data processing, training, prediction, and results
    ├── src/
    ├── tests/
    ├── config/
    ├── data/
    ├── models/
    ├── results/
    └── requirements.txt
```

## Run the frontend

Node.js 20.19+ or 22.12+ is required:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

To display the Mapbox map, set the following variable in `frontend/.env`:

```text
VITE_MAPBOX_TOKEN=your_mapbox_public_access_token
```

Run `npm run build` to create a production build. Vite reads the data and visualization outputs directly from `backend/results/frontend/`.

## Backend environment

Python 3.9 or 3.10 is recommended:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, if XGBoost or LightGBM reports that `libomp.dylib` is missing, install it with `brew install libomp`.

## Data and model pipeline

The repository includes model inputs, trained models, and frontend-ready results. To retrain the models and publish new results, run:

```bash
cd backend
python src/train_models.py
python src/predict.py
python src/generate_visualizations.py
```

You can also run each stage separately:

```bash
python src/run_pipeline.py prepare
python src/run_pipeline.py train
python src/run_pipeline.py publish
```

Run `python src/run_pipeline.py all` to execute the complete pipeline in sequence. Add `--dry-run` to preview the execution order without running the stages.

Large raw datasets are not tracked by Git. To process data from the raw source files, use the following directory structure:

```text
backend/data/raw/
├── satellite/  # NetCDF files whose names contain YYYYMMDD
└── station/    # CN-Reanalysis-daily-YYYYMMDD00.csv files; subdirectories are supported
```

Satellite data must contain at least `lat`, `lon`, and `PM2.5`. Station data must contain at least `lat`, `lon`, `U(m/s)`, `V(m/s)`, `TEMP(K)`, `RH(%)`, `PSFC(Pa)`, and the source field `PM2.5(微克每立方米)`.

Training uses seven input features to build XGBoost, LightGBM, random forest, and deep learning models, then combines their outputs with Ridge regression. Trained artifacts are stored in `backend/models/`, and predictions are written to `backend/results/frontend/data/final_predictions.csv`.

## Validation

```bash
cd backend
python -m unittest discover -s tests -v
python src/predict.py --output /tmp/airpollution_predictions.csv

cd ../frontend
npm audit
npm run build
```
