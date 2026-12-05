



import sys
from pathlib import Path

import pandas as pd

# Locate the project folder containing train.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from train import (
    FEATURES,
    TARGET,
    preprocess_data,
    calculate_metrics
)


def test_preprocessing_splits_data():

    rows = []

    crops = [
        "rice",
        "maize",
        "chickpea",
        "mungbean",
        "pigeonpea",
        "mothbean",
        "kidneybean"
    ]

    for i in range(70):

        row = {
            feature: float(i + 1)
            for feature in FEATURES
        }

        row[TARGET] = crops[i % len(crops)]

        rows.append(row)

    df = pd.DataFrame(rows)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    assert len(X_train) + len(X_test) == len(df)

    assert list(X_train.columns) == FEATURES

    assert set(y_train.unique()) == set(crops)

    assert len(X_train) == 56

    assert len(X_test) == 14


def test_metrics_are_valid():

    metrics = calculate_metrics(
        ["rice", "maize", "rice", "maize"],
        ["rice", "maize", "maize", "maize"]
    )

    for key in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]:

        assert 0 <= metrics[key] <= 1
