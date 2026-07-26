"""训练和预测共用的模型契约。"""

from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = BACKEND_DIR / "data" / "model_input.csv"
DEFAULT_MODEL_DIR = BACKEND_DIR / "models"
DEFAULT_EVALUATION_DIR = BACKEND_DIR / "results" / "training_evaluation"
DEFAULT_PREDICTION_PATH = (
    BACKEND_DIR / "results" / "frontend" / "data" / "final_predictions.csv"
)

FEATURE_COLUMNS = [
    "U(m/s)",
    "V(m/s)",
    "TEMP(K)",
    "RH(%)",
    "PSFC(Pa)",
    "PM2.5_satellite(μg/m³)",
    "elevation",
]
TARGET_COLUMN = "PM2.5_diff(μg/m³)"
BASE_MODEL_NAMES = ["xgboost", "lightgbm", "random_forest", "deep_learning"]
MODEL_FILENAMES = {
    "scaler": "scaler.pkl",
    "xgboost": "xgboost_model.pkl",
    "lightgbm": "lightgbm_model.pkl",
    "random_forest": "random_forest_model.pkl",
    "deep_learning": "dl_model.pth",
    "meta_model": "meta_model.pkl",
    "manifest": "model_manifest.json",
}

# 原始数据使用中文单位名；建模阶段统一为国际单位符号，防止训练和预测列名漂移。
COLUMN_ALIASES = {
    "PM2.5_satellite(微克每立方米)": "PM2.5_satellite(μg/m³)",
    "PM2.5_diff(微克每立方米)": "PM2.5_diff(μg/m³)",
}


def canonicalize_columns(data):
    """返回使用统一建模列名的数据副本。"""

    return data.rename(columns=COLUMN_ALIASES).copy()


def require_columns(data, columns, source):
    """在进入模型前给出明确的缺列错误。"""

    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"{source} 缺少模型所需字段：{missing}")
