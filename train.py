
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "set5_crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Dataset columns
FEATURES = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "temperature_c",
    "rainfall_mm",
    "soil_ph",
    "humidity_pct"
]

TARGET = "crop"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    df = df[required].dropna()

    return df


def perform_eda(df):
    print("\nDataset Information")
    print(df.info())

    print("\nDataset Shape:", df.shape)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nCrop Distribution:\n", df[TARGET].value_counts())

    df[TARGET].value_counts().plot(kind="bar")
    plt.title("Crop Distribution")
    plt.xlabel("Crop")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "crop_distribution.png")
    plt.close()

    df[FEATURES].hist(figsize=(12, 8))
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "feature_distribution.png")
    plt.close()


def preprocess_data(df):
    X = df[FEATURES]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        )
    }


def train_and_evaluate(
    X_train,
    X_test,
    y_train,
    y_test,
    use_mlflow=True
):
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            random_state=42
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000
        )
    }

    results = {}
    trained_models = {}

    mlflow_module = None

    if use_mlflow:
        try:
            import mlflow
            import mlflow.sklearn

            mlflow_module = mlflow
            mlflow.set_experiment("Crop Recommendation")

        except ImportError:
            print("MLflow is not installed. Continuing without MLflow.")

    for name, model in models.items():

        if mlflow_module:
            run_context = mlflow_module.start_run(run_name=name)
        else:
            from contextlib import nullcontext
            run_context = nullcontext()

        with run_context:

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            metrics = calculate_metrics(y_test, predictions)

            results[name] = metrics
            trained_models[name] = model

            print(f"\n{name} Results:")
            print(metrics)

            print(
                classification_report(
                    y_test,
                    predictions,
                    zero_division=0
                )
            )

            if mlflow_module:
                mlflow_module.log_params(
                    {"model": name, "random_state": 42}
                )
                mlflow_module.log_metrics(metrics)
                mlflow_module.sklearn.log_model(
                    model,
                    artifact_path="model"
                )

    best_name = max(
        results,
        key=lambda name: results[name]["macro_f1"]
    )

    best_model = trained_models[best_name]

    # Save the best model
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib"
    )

    # Save evaluation metrics
    output = {
        "results": results,
        "best_model": best_name
    }

    with open(MODEL_DIR / "metrics.json", "w") as file:
        json.dump(output, file, indent=4)

    # Confusion matrix
    predictions = best_model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=best_model.classes_
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=best_model.classes_
    )

    display.plot(xticks_rotation=45)
    plt.title("Crop Recommendation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png")
    plt.close()

    print("\nBest Model:", best_name)
    print("Best Macro F1:", results[best_name]["macro_f1"])
    print("Model saved successfully.")

    return results, best_name


def main(use_mlflow=True):
    df = load_data(DATA_PATH)

    perform_eda(df)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    print("\nTraining Records:", len(X_train))
    print("Testing Records:", len(X_test))

    return train_and_evaluate(
        X_train,
        X_test,
        y_train,
        y_test,
        use_mlflow=use_mlflow
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run training without MLflow"
    )

    args = parser.parse_args()

    main(use_mlflow=not args.no_mlflow)



