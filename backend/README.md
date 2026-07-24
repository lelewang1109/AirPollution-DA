# Backend Pipeline and Results

The backend is an offline data-processing and model-analysis pipeline; it does not expose a web API. The Vite frontend loads its generated CSV, GeoJSON, HTML, and PNG files directly.

## Environment

Python 3.9 or 3.10 is recommended because the pinned dependencies match the model-training environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, run `brew install libomp` if XGBoost or LightGBM reports that `libomp.dylib` is missing.

## Execution order

When the final model input already exists, regenerate predictions and frontend charts with:

```bash
python src/predict.py
python src/generate_visualizations.py
```

To rebuild from raw data, place the source files under `data/raw/` and run:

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

## Directory responsibilities

```text
backend/
├── src/
│   ├── preprocess_satellite.py # Crop satellite NetCDF data
│   ├── preprocess_station.py   # Select Shanghai monitoring stations
│   ├── align_data.py           # Align satellite grids with stations
│   ├── merge_aligned_csv.py    # Merge daily alignment results
│   ├── select_model_columns.py # Create the final model input
│   ├── model_architecture.py   # Shared deep-learning model definitions
│   ├── train_models.py         # Train four base models and the meta-model
│   ├── predict.py              # Generate batch predictions
│   └── generate_visualizations.py
├── config/                     # Shanghai boundary and station configuration
├── data/model_input.csv        # 54,775 final model-input rows
├── models/                     # Models loaded by the prediction pipeline
└── results/
    ├── frontend/data/          # Frontend and spatial data
    ├── frontend/visualizations/# Frontend analysis charts
    ├── metrics/                # Descriptive statistics and model metrics
    ├── training_evaluation/    # Training plots and test-set predictions
    └── result_mapping.csv      # Frontend module-to-result mapping
```

See `models/README.md` for model-file details. Large raw datasets are intentionally excluded; the final model input, trained models, and generated presentation outputs are retained.
