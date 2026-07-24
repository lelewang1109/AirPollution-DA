import pandas as pd
import numpy as np
import torch
import pickle
from pathlib import Path

from model_architecture import EnhancedDeepModel

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BACKEND_DIR / "models"
RESULT_PATH = BACKEND_DIR / "results" / "frontend" / "data" / "final_predictions.csv"

def preprocess_data(data):
    # Keep dates as strings so the frontend receives stable ISO-like values.
    if 'date' in data.columns:
        data['date'] = data['date'].astype(str)

    # Process added elevation feature and other features
    for column in ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)',
                 'PM2.5_satellite(ug/m3)', 'PM2.5_diff(ug/m3)', 'elevation']:
        if column in data.columns:
            # Handle missing values
            if data[column].isnull().sum() > 0:
                data[column].fillna(data[column].median(), inplace=True)  # Fill with median

            # Handle outliers (keep values within 99% percentile)
            lower = data[column].quantile(0.01)
            upper = data[column].quantile(0.99)
            data[column] = data[column].clip(lower=lower, upper=upper)

    return data

def load_models_and_scaler(model_dir):
    # Load the feature scaler.
    with open(model_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Load the conventional base models.
    base_models = {}
    for model_name in ['xgboost', 'lightgbm', 'random_forest']:
        with open(model_dir / f"{model_name}_model.pkl", "rb") as f:
            base_models[model_name] = pickle.load(f)

    # Restore the deep-learning model.
    dl_model_path = model_dir / "dl_model.pth"
    checkpoint = torch.load(dl_model_path, map_location="cpu")
    dl_model = EnhancedDeepModel(
        input_dim=checkpoint['input_dim'],
        hidden_layers=checkpoint['hidden_layers'],
        dropout_rate=checkpoint['dropout_rate'],
        activation=checkpoint['activation']
    )
    dl_model.load_state_dict(checkpoint['model_state'])
    dl_model.eval()
    base_models['deep_learning'] = dl_model

    # Load the ensemble meta-model.
    with open(model_dir / "meta_model.pkl", "rb") as f:
        meta_model = pickle.load(f)

    return base_models, meta_model, scaler

def predict(data, base_models, meta_model, scaler, features):
    data = preprocess_data(data.copy())
    
    # Extract and standardize the feature matrix.
    X = data[features].values
    X_scaled = scaler.transform(X)

    # Generate base-model predictions.
    base_predictions = {}
    for name, model in base_models.items():
        if name == 'deep_learning':
            with torch.no_grad():
                tensor_X = torch.tensor(X_scaled, dtype=torch.float32)
                preds = model(tensor_X).numpy().flatten()
        else:
            preds = model.predict(X_scaled)
        base_predictions[name] = preds

    # Combine the base predictions with the meta-model.
    meta_X = np.column_stack(list(base_predictions.values()))
    final_predictions = meta_model.predict(meta_X)

    return final_predictions, base_predictions

def main():
    data = pd.read_csv(BACKEND_DIR / "data" / "model_input.csv")

    # Exclude dates, identifiers, coordinates, and targets from the feature set.
    features = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)',
              'PM2.5_satellite(ug/m3)', 'elevation']

    base_models, meta_model, scaler = load_models_and_scaler(MODEL_DIR)

    final_predictions, base_predictions = predict(data, base_models, meta_model, scaler, features)

    # Add every model output to the original records.
    data['pred_ensemble'] = final_predictions
    for name, preds in base_predictions.items():
        data[f'pred_{name}'] = preds

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(RESULT_PATH, index=False)
    print(f"Predictions saved to {RESULT_PATH}")

if __name__ == "__main__":
    main()
