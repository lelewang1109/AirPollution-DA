"""使用 flow_0430 训练得到的集成模型进行批量预测。"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model_architecture import EnhancedDeepModel
from model_config import (
    BASE_MODEL_NAMES,
    DEFAULT_INPUT_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_PREDICTION_PATH,
    FEATURE_COLUMNS,
    MODEL_FILENAMES,
)
from model_preprocessing import preprocess_model_data


def load_manifest(model_dir):
    manifest_path = model_dir / MODEL_FILENAMES["manifest"]
    if not manifest_path.exists():
        return {"features": FEATURE_COLUMNS, "base_models": BASE_MODEL_NAMES}

    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("features") != FEATURE_COLUMNS:
        raise ValueError(
            "模型清单中的特征顺序与当前代码不一致；请使用同一版本的训练和预测代码。"
        )
    if manifest.get("base_models") != BASE_MODEL_NAMES:
        raise ValueError("模型清单中的基模型顺序与当前代码不一致。")
    return manifest


def _load_pickle(path):
    with path.open("rb") as file:
        return pickle.load(file)


def load_models_and_scaler(model_dir):
    model_dir = Path(model_dir)
    load_manifest(model_dir)

    required = [model_dir / filename for key, filename in MODEL_FILENAMES.items() if key != "manifest"]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"模型目录缺少文件：{missing}")

    scaler = _load_pickle(model_dir / MODEL_FILENAMES["scaler"])
    if getattr(scaler, "n_features_in_", len(FEATURE_COLUMNS)) != len(FEATURE_COLUMNS):
        raise ValueError("标准化器的输入维度与当前特征数量不一致。")

    base_models = {
        name: _load_pickle(model_dir / MODEL_FILENAMES[name])
        for name in BASE_MODEL_NAMES
        if name != "deep_learning"
    }

    checkpoint = torch.load(
        model_dir / MODEL_FILENAMES["deep_learning"],
        map_location="cpu",
    )
    if checkpoint["input_dim"] != len(FEATURE_COLUMNS):
        raise ValueError("深度学习模型的输入维度与当前特征数量不一致。")
    dl_model = EnhancedDeepModel(
        input_dim=checkpoint["input_dim"],
        hidden_layers=checkpoint["hidden_layers"],
        dropout_rate=checkpoint["dropout_rate"],
        activation=checkpoint["activation"],
    )
    dl_model.load_state_dict(checkpoint["model_state"])
    dl_model.eval()
    base_models["deep_learning"] = dl_model

    meta_model = _load_pickle(model_dir / MODEL_FILENAMES["meta_model"])
    if getattr(meta_model, "n_features_in_", len(BASE_MODEL_NAMES)) != len(BASE_MODEL_NAMES):
        raise ValueError("元模型的输入维度与基模型数量不一致。")
    return base_models, meta_model, scaler


def predict(data, base_models, meta_model, scaler, features=FEATURE_COLUMNS):
    processed = preprocess_model_data(data, include_target=False)
    scaled_features = scaler.transform(processed[features].to_numpy())

    base_predictions = {}
    for name in BASE_MODEL_NAMES:
        model = base_models[name]
        if name == "deep_learning":
            with torch.no_grad():
                values = torch.as_tensor(scaled_features, dtype=torch.float32)
                predictions = model(values).numpy().ravel()
        else:
            model_input = (
                pd.DataFrame(scaled_features, columns=features)
                if name == "lightgbm"
                else scaled_features
            )
            predictions = model.predict(model_input)
        base_predictions[name] = predictions

    meta_features = np.column_stack(
        [base_predictions[name] for name in BASE_MODEL_NAMES]
    )
    # 旧版 sklearn 序列化的 Ridge 在新版 NumPy 下可能发出无害的浮点警告；
    # 下方有限值校验负责拦截真正异常的输出。
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ensemble_predictions = meta_model.predict(meta_features)
    invalid = [
        name for name, values in base_predictions.items() if not np.isfinite(values).all()
    ]
    if not np.isfinite(ensemble_predictions).all():
        invalid.append("ensemble")
    if invalid:
        raise ValueError(f"以下模型生成了 NaN 或无穷大预测：{invalid}")
    return ensemble_predictions, base_predictions


def parse_args():
    parser = argparse.ArgumentParser(description="批量生成 PM2.5 偏差预测结果")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="模型输入 CSV")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="模型文件目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_PREDICTION_PATH, help="预测结果 CSV")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"模型输入不存在：{args.input}")

    data = pd.read_csv(args.input)
    base_models, meta_model, scaler = load_models_and_scaler(args.model_dir)
    ensemble_predictions, base_predictions = predict(
        data, base_models, meta_model, scaler
    )

    result = data.copy()
    result["pred_ensemble"] = ensemble_predictions
    for name in BASE_MODEL_NAMES:
        result[f"pred_{name}"] = base_predictions[name]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"预测完成：{len(result):,} 条记录 -> {args.output}")


if __name__ == "__main__":
    main()
