"""Guard the original float32 prediction precision across CSV round trips."""
import numpy as np
import pandas as pd

from p3bind.ranking import read_prediction_csv


def test_prediction_dtype_roundtrip(tmp_path):
    pred = pd.DataFrame({"y_pred": np.array([3.1415927, 3.1415937], dtype=np.float32),
                         "y_true": [3.5, 4.0]})
    path = tmp_path / "test_predictions.csv"
    pred.to_csv(path, index=False)
    recovered = read_prediction_csv(path)
    assert recovered.y_pred.dtype == np.float32
    np.testing.assert_array_equal(pred.y_pred, recovered.y_pred)
    assert recovered.y_true.dtype == np.float64


def test_history_precision_unchanged(tmp_path):
    path = tmp_path / "history.csv"
    pd.DataFrame({"val_rmse": [0.123456789012345]}).to_csv(path, index=False)
    assert read_prediction_csv(path).val_rmse.dtype == np.float64
