
import sys
from pathlib import Path

# Find the folder containing train.py
PROJECT_ROOT = next(
    (
        folder
        for folder in Path(__file__).resolve().parents
        if (folder / "train.py").is_file()
    ),
    None
)

if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "train.py not found. Check the project folder structure."
    )

# Add project folder to Python path
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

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

    # Check train and test data sizes
    assert len(X_train) + len(X_test) == len(df)

    # Check feature columns
    assert list(X_train.columns) == FEATURES

    # Check all crop classes are present
    assert set(y_train.unique()) == set(crops)


def test_metrics_are_valid():

    metrics = calculate_metrics(
        ["rice", "maize", "rice", "maize"],
        ["rice", "maize", "maize", "maize"]
    )

    # Check evaluation metrics
    for key in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]:

        assert 0 <= metrics[key] <= 1


