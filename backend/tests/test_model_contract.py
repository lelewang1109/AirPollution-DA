import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR / "src"))

from model_architecture import EnhancedDeepModel  # noqa: E402
from align_data import surrounding_pm25  # noqa: E402
from model_config import (  # noqa: E402
    BACKEND_DIR as CONFIG_BACKEND_DIR,
    DEFAULT_EVALUATION_DIR,
    DEFAULT_INPUT_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_PREDICTION_PATH,
    FEATURE_COLUMNS,
    MODEL_FILENAMES,
    TARGET_COLUMN,
    absolute_path,
)
from model_preprocessing import preprocess_model_data  # noqa: E402


class ModelContractTest(unittest.TestCase):
    def sample_data(self):
        values = {
            column: np.linspace(index, index + 4, 5)
            for index, column in enumerate(FEATURE_COLUMNS)
        }
        values["PM2.5_satellite(微克每立方米)"] = values.pop(
            "PM2.5_satellite(μg/m³)"
        )
        values["PM2.5_diff(微克每立方米)"] = [1.0, 2.0, np.nan, 4.0, 1000.0]
        values["date"] = ["2018-01-01"] * 5
        return pd.DataFrame(values)

    def test_training_preprocessing_normalizes_aliases_and_fills_values(self):
        result = preprocess_model_data(self.sample_data(), include_target=True)
        self.assertTrue(set(FEATURE_COLUMNS).issubset(result.columns))
        self.assertIn(TARGET_COLUMN, result.columns)
        self.assertFalse(result[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().any().any())
        self.assertLess(result[TARGET_COLUMN].max(), 1000.0)

    def test_prediction_preprocessing_does_not_require_target(self):
        data = self.sample_data().drop(columns=["PM2.5_diff(微克每立方米)"])
        result = preprocess_model_data(data, include_target=False)
        self.assertEqual(result[FEATURE_COLUMNS].shape, (5, 7))

    def test_deep_model_supports_reference_layer_shapes(self):
        for hidden_layers in ([128, 64, 32], [512, 256, 128, 64]):
            model = EnhancedDeepModel(7, hidden_layers, 0.2, "relu")
            model.eval()
            output = model(torch.zeros((3, 7), dtype=torch.float32))
            self.assertEqual(tuple(output.shape), (3, 1))

    def test_checked_in_manifest_matches_code_contract(self):
        path = BACKEND_DIR / "models" / MODEL_FILENAMES["manifest"]
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["features"], FEATURE_COLUMNS)
        self.assertEqual(manifest["target"], TARGET_COLUMN)

    def test_alignment_averages_the_surrounding_satellite_grid(self):
        satellite = pd.DataFrame(
            {
                "lat": [32.0, 32.0, 31.0, 31.0],
                "lon": [121.0, 122.0, 121.0, 122.0],
                "PM2.5": [10.0, 20.0, 30.0, 40.0],
            }
        )
        self.assertEqual(surrounding_pm25(31.5, 121.5, satellite), 25.0)

    def test_runtime_paths_are_absolute(self):
        paths = [
            CONFIG_BACKEND_DIR,
            DEFAULT_INPUT_PATH,
            DEFAULT_MODEL_DIR,
            DEFAULT_EVALUATION_DIR,
            DEFAULT_PREDICTION_PATH,
            absolute_path("data/model_input.csv"),
        ]
        self.assertTrue(all(path.is_absolute() for path in paths))


if __name__ == "__main__":
    unittest.main()
