# AirPollution-DA

AirPollution-DA is a visual analytics system for predicting PM2.5 bias after aligning multisource air-pollution data. This streamlined distribution includes the production frontend, offline backend pipeline, trained models, and generated results. The frontend reads its only result copy directly from `backend/results/frontend/`.

## Clone the repository

Model files are managed with Git LFS. Install Git LFS before the first clone, then run:

```bash
git lfs install
git clone https://github.com/lelewang1109/AirPollution-DA.git
```

## Run the frontend

```bash
cd frontend
npm install
cp .env.example .env
# Set VITE_MAPBOX_TOKEN in .env to enable the map.
npm run dev
```

Open the address printed by Vite, usually `http://localhost:5173/`. Run `npm run build` to create a production build.

## Data and model pipeline

```text
Raw satellite and monitoring-station data
  → preprocessing and spatiotemporal alignment
  → backend/data/model_input.csv
  → model training (backend/models)
  → batch prediction (backend/results/frontend/data/final_predictions.csv)
  → chart generation (backend/results/frontend/visualizations)
  → Vite frontend
```

The repository already includes the trained models and generated results. In most cases, only the frontend needs to be started. See [`backend/README.md`](backend/README.md) for model retraining, prediction, and the staged pipeline; see [`backend/FLOW_0430_MAPPING.md`](backend/FLOW_0430_MAPPING.md) for the mapping from the original graduation-project scripts.

## Repository structure

```text
.
├── frontend/                         # Vite application source
└── backend/
    ├── src/                          # Data, training, prediction, and chart scripts
    ├── tests/                        # Model-contract and preprocessing tests
    ├── config/                       # Shanghai boundary and station configuration
    ├── data/model_input.csv          # Final model input
    ├── models/                       # Scaler and five trained model files
    └── results/
        ├── frontend/                 # Data and charts served by Vite
        ├── metrics/                  # Statistics and evaluation metrics
        └── training_evaluation/      # Training, validation, and test outputs
```

## Core capabilities

- Align satellite grids with ground monitoring-station observations.
- Predict the dynamic difference between observed and satellite-derived PM2.5.
- Combine XGBoost, LightGBM, random forest, and a residual neural network through a ridge-regression meta-model.
- Explore temporal patterns, model performance, predictions, and spatial distributions interactively.
