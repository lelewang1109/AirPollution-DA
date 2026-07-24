import pandas as pd
import numpy as np
import torch
import pickle
from pathlib import Path

from model_architecture import EnhancedDeepModel

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BACKEND_DIR / "models"
RESULT_PATH = BACKEND_DIR / "results" / "frontend" / "data" / "final_predictions.csv"

# 数据预处理函数
def preprocess_data(data):
    data = data.rename(columns={
        'PM2.5_satellite(微克每立方米)': 'PM2.5_satellite(μg/m³)',
        'PM2.5_diff(微克每立方米)': 'PM2.5_diff(μg/m³)'
    })

    # 确保 'date' 列保持为字符串类型
    if 'date' in data.columns:
        data['date'] = data['date'].astype(str)

    # Process added elevation feature and other features
    for column in ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)',
                 'PM2.5_satellite(μg/m³)', 'PM2.5_diff(μg/m³)', 'elevation']:
        if column in data.columns:
            # Handle missing values
            if data[column].isnull().sum() > 0:
                data[column].fillna(data[column].median(), inplace=True)  # Fill with median

            # Handle outliers (keep values within 99% percentile)
            lower = data[column].quantile(0.01)
            upper = data[column].quantile(0.99)
            data[column] = data[column].clip(lower=lower, upper=upper)

    return data

# 加载模型和标准化参数
def load_models_and_scaler(model_dir):
    # 加载标准化器
    with open(model_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # 加载基模型
    base_models = {}
    for model_name in ['xgboost', 'lightgbm', 'random_forest']:
        with open(model_dir / f"{model_name}_model.pkl", "rb") as f:
            base_models[model_name] = pickle.load(f)

    # 加载深度学习模型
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

    # 加载元模型
    with open(model_dir / "meta_model.pkl", "rb") as f:
        meta_model = pickle.load(f)

    return base_models, meta_model, scaler

# 预测函数
def predict(data, base_models, meta_model, scaler, features):
    # 数据预处理
    data = preprocess_data(data.copy())  # 创建副本进行预处理
    
    # 提取特征列并标准化
    X = data[features].values
    X_scaled = scaler.transform(X)

    # 基模型预测
    base_predictions = {}
    for name, model in base_models.items():
        if name == 'deep_learning':
            with torch.no_grad():
                tensor_X = torch.tensor(X_scaled, dtype=torch.float32)
                preds = model(tensor_X).numpy().flatten()
        else:
            preds = model.predict(X_scaled)
        base_predictions[name] = preds

    # 元模型预测
    meta_X = np.column_stack(list(base_predictions.values()))
    final_predictions = meta_model.predict(meta_X)

    return final_predictions, base_predictions

# 主预测流程
def main():
    # 加载数据
    data = pd.read_csv(BACKEND_DIR / "data" / "model_input.csv")

    # 定义特征列（不包括 date 列和其他非特征列）
    features = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)',
              'PM2.5_satellite(μg/m³)', 'elevation']

    # 加载模型和标准化参数
    base_models, meta_model, scaler = load_models_and_scaler(MODEL_DIR)

    # 进行预测
    final_predictions, base_predictions = predict(data, base_models, meta_model, scaler, features)

    # 将预测结果添加到原始数据框
    data['pred_ensemble'] = final_predictions
    for name, preds in base_predictions.items():
        data[f'pred_{name}'] = preds

    # 保存预测结果
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(RESULT_PATH, index=False)
    print(f"预测结果已保存到 {RESULT_PATH}")

if __name__ == "__main__":
    main()
