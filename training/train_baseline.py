import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "support_tickets_classification.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "tfidf_logistic_regression.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "baseline_metrics.json"
DEFAULT_CATEGORY_METRICS_PATH = PROJECT_ROOT / "models" / "baseline_category_metrics.csv"
DEFAULT_CONFUSION_MATRIX_PATH = PROJECT_ROOT / "models" / "baseline_confusion_matrix.csv"
DEFAULT_MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_MLFLOW_EXPERIMENT_NAME = "support-ticket-classification"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a TF-IDF + Logistic Regression baseline."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument(
        "--category-metrics-path",
        type=Path,
        default=DEFAULT_CATEGORY_METRICS_PATH,
    )
    parser.add_argument(
        "--confusion-matrix-path",
        type=Path,
        default=DEFAULT_CONFUSION_MATRIX_PATH,
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def validate_data(df: pd.DataFrame) -> None:
    required_columns = {"ticket", "category"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("ticket and category must not contain missing values")

    if (df["ticket"].astype(str).str.strip() == "").any():
        raise ValueError("ticket must not contain empty text")

    if (df["category"].astype(str).str.strip() == "").any():
        raise ValueError("category must not contain empty labels")


def train_baseline(
    df: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[Pipeline, pd.Series, pd.Series, pd.Series]:
    train_text, test_text, train_category, test_category = train_test_split(
        df["ticket"],
        df["category"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"],
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(train_text, train_category)
    return pipeline, test_text, test_category, train_category


def write_metrics(
    pipeline: Pipeline,
    test_text: pd.Series,
    test_category: pd.Series,
    train_category: pd.Series,
    category_metrics_path: Path,
    confusion_matrix_path: Path,
    metrics_path: Path,
    test_size: float,
    random_state: int,
) -> dict:
    predictions = pipeline.predict(test_text)
    report = classification_report(
        test_category,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    category_accuracy = {}
    for category in pipeline.classes_.tolist():
        actual_binary = test_category.eq(category)
        predicted_binary = pd.Series(predictions, index=test_category.index).eq(category)
        category_accuracy[category] = (
            (actual_binary & predicted_binary).sum()
            + (~actual_binary & ~predicted_binary).sum()
        ) / len(test_category)

    category_metrics = []
    for category in sorted(pipeline.classes_.tolist()):
        category_metrics.append(
            {
                "category": category,
                "accuracy": float(category_accuracy[category]),
                "precision": report[category]["precision"],
                "recall": report[category]["recall"],
                "f1_score": report[category]["f1-score"],
                "support": int(report[category]["support"]),
            }
        )

    category_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(category_metrics).to_csv(category_metrics_path, index=False)

    labels = pipeline.classes_.tolist()
    matrix = confusion_matrix(test_category, predictions, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(confusion_matrix_path)

    metrics = {
        "model": "tfidf_logistic_regression",
        "accuracy": accuracy_score(test_category, predictions),
        "weighted_f1": report["weighted avg"]["f1-score"],
        "macro_f1": report["macro avg"]["f1-score"],
        "train_rows": int(len(train_category)),
        "test_rows": int(len(test_category)),
        "test_size": test_size,
        "random_state": random_state,
        "category_f1": {
            row["category"]: row["f1_score"] for row in category_metrics
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


def log_training_run(
    parameters: dict[str, str | int | float | bool],
    metrics: dict[str, float],
    artifacts: tuple[Path, ...],
) -> str:
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI)
    )
    mlflow.set_experiment(
        os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_MLFLOW_EXPERIMENT_NAME)
    )

    with mlflow.start_run(run_name="baseline-tfidf-logistic-regression") as run:
        mlflow.log_params(parameters)
        mlflow.log_metrics(metrics)
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))

    return run.info.run_id


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    validate_data(df)

    pipeline, test_text, test_category, train_category = train_baseline(
        df,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_path)

    metrics = write_metrics(
        pipeline=pipeline,
        test_text=test_text,
        test_category=test_category,
        train_category=train_category,
        category_metrics_path=args.category_metrics_path,
        confusion_matrix_path=args.confusion_matrix_path,
        metrics_path=args.metrics_path,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    mlflow_run_id = log_training_run(
        parameters={
            "model": "tfidf_logistic_regression",
            "test_size": args.test_size,
            "random_state": args.random_state,
            "train_rows": int(metrics["train_rows"]),
            "test_rows": int(metrics["test_rows"]),
            "tfidf_ngram_range": "(1, 2)",
            "tfidf_sublinear_tf": True,
            "tfidf_min_df": 2,
            "logistic_regression_max_iter": 1000,
            "logistic_regression_class_weight": "balanced",
        },
        metrics={
            "accuracy": float(metrics["accuracy"]),
            "weighted_f1": float(metrics["weighted_f1"]),
            "macro_f1": float(metrics["macro_f1"]),
        },
        artifacts=(
            args.model_path,
            args.metrics_path,
            args.category_metrics_path,
            args.confusion_matrix_path,
        ),
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"model={args.model_path}")
    print(f"category_metrics={args.category_metrics_path}")
    print(f"confusion_matrix={args.confusion_matrix_path}")
    print(f"mlflow_run_id={mlflow_run_id}")


if __name__ == "__main__":
    main()
