# Test training
"""
Test suite for training utilities.
"""

import pytest
from src.training.metrics import calculate_rmse, calculate_mae, calculate_r2_score, calculate_pearson_correlation

def test_basic_regression_metrics():
    y_true = [0.5, 2.0, 1.5]
    y_pred = [0.4, 1.8, 2.0]
    rmse = calculate_rmse(y_true, y_pred)
    mae = calculate_mae(y_true, y_pred)
    r2 = calculate_r2_score(y_true, y_pred)
    corr, p = calculate_pearson_correlation(y_true, y_pred)
    assert rmse >= 0
    assert mae >= 0
    assert -1 <= r2 <= 1
    assert -1 <= corr <= 1
