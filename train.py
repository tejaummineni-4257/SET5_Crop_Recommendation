import argparse
import json
import os
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

DATA_PATH = os.getenv("DATA_PATH", "data/set5_crop_recommendation.csv")
TARGET = "crop"
FEATURES = [
    "nitrogen", "phosphorus", "potassium", "temperature_c",
    "rainfall_mm", "soil_ph", "humidity_pct"
]

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    return df

def perform_eda(df):
    os.makedirs("reports", exist_ok=True)
    print("Dataset shape:", df.shape)
    print("\\nData types:\\n", df.dtypes)
    print("\\nSummary statistics:\\n", df.describe(include="all"))
    print("\\nMissing values:\\n", df.isnull().sum())
    print("\\nDuplicate records:", df.duplicated().sum())
    print("\\nCrop distribution:\\n", df[TARGET].value_counts())

    plt.figure(figsize=(9, 5))
    sns.countplot(data=df, x=TARGET, order=df[TARGET].value_counts().index)
    plt.title("Crop Category Distribution")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("reports/crop_distribution.png")
    plt.close()

    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x=TARGET, y="rainfall_mm")
    plt.title("Rainfall Distribution by Crop")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("reports/rainfall_by_crop.png")
    plt.close()

def preprocess_data(df):
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

def build_models():
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=200, random_state=42, class_weight="balanced"
            ))
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=3000, random_state=42
            ))
        ])
    }

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ))
    }

def train_and_evaluate(X_train, X_test, y_train, y_test, use_mlflow=True):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    results = {}
    fitted_models = {}

    if use_mlflow:
        mlflow.set_experiment("SET5_Crop_Recommendation")

    for model_name, model in build_models().items():
        if use_mlflow:
            run_context = mlflow.start_run(run_name=model_name)
        else:
            run_context = None

        if use_mlflow:
            run_context.__enter__()
        try:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            metrics = calculate_metrics(y_test, predictions)
            results[model_name] = metrics
            fitted_models[model_name] = model

            if use_mlflow:
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("test_size", 0.20)
                mlflow.log_param("random_state", 42)
                if model_name == "RandomForest":
                    mlflow.log_param("n_estimators", 200)
                else:
                    mlflow.log_param("max_iter", 3000)
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(model, artifact_path="model")

            print(f"\\n{model_name} metrics:", metrics)
            print(classification_report(y_test, predictions, zero_division=0))
        finally:
            if use_mlflow:
                mlflow.end_run()

    best_name = max(results, key=lambda name: results[name]["macro_f1"])
    best_model = fitted_models[best_name]
    joblib.dump(best_model, "models/best_model.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=4)

    best_predictions = best_model.predict(X_test)
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, best_predictions, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png")
    plt.close()

    print("\\nBest model:", best_name)
    print("Saved model: models/best_model.joblib")
    return results, best_name

def run_training(path=DATA_PATH, use_mlflow=True):
    df = load_data(path)
    perform_eda(df)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    return train_and_evaluate(
        X_train, X_test, y_train, y_test, use_mlflow=use_mlflow
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    run_training(args.data, use_mlflow=not args.no_mlflow)
