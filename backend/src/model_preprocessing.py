import pandas as pd

from model_config import FEATURE_COLUMNS, TARGET_COLUMN, canonicalize_columns, require_columns


def preprocess_model_data(data, include_target=True):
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
