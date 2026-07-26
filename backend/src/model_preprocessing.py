"""与 flow_0430 一致的模型数据预处理。"""

import pandas as pd

from model_config import FEATURE_COLUMNS, TARGET_COLUMN, canonicalize_columns, require_columns


def preprocess_model_data(data, include_target=True):
    """统一列名，并用中位数填补、1%/99% 分位数截断数值。

    该处理逻辑沿用 ``flow_0430/4_model.py`` 与 ``5_predict.py``。训练时会处理
    目标列；批量预测时只处理输入特征，因而也支持没有实测目标的数据。
    """

    processed = canonicalize_columns(data)
    required = FEATURE_COLUMNS + ([TARGET_COLUMN] if include_target else [])
    require_columns(processed, required, "输入数据")

    if "date" in processed.columns:
        processed["date"] = processed["date"].astype(str)

    for column in required:
        processed[column] = pd.to_numeric(processed[column], errors="coerce")
        median = processed[column].median()
        if pd.isna(median):
            raise ValueError(f"字段 {column} 没有可用于建模的数值")
        processed[column] = processed[column].fillna(median)
        lower = processed[column].quantile(0.01)
        upper = processed[column].quantile(0.99)
        processed[column] = processed[column].clip(lower=lower, upper=upper)

    return processed
