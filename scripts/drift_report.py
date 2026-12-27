import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "support_tickets_classification.csv"
)
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "drift" / "data_drift.html"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "drift" / "summary.json"
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible Evidently data drift report."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def validate_data(data: pd.DataFrame) -> None:
    required_columns = {"ticket", "category"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if data[list(required_columns)].isna().any().any():
        raise ValueError("ticket and category must not contain missing values")
    if (data["ticket"].astype(str).str.strip() == "").any():
        raise ValueError("ticket must not contain empty text")
    if (data["category"].astype(str).str.strip() == "").any():
        raise ValueError("category must not contain empty labels")


def build_drift_features(data: pd.DataFrame) -> pd.DataFrame:
    validate_data(data)
    tickets = data["ticket"].astype(str)
    return pd.DataFrame(
        {
            "category": data["category"].astype(str).to_numpy(),
            "ticket_character_count": tickets.str.len().to_numpy(),
            "ticket_word_count": tickets.map(
                lambda ticket: len(str(ticket).split())
            ).to_numpy(),
            "ticket_sentence_count": tickets.str.count(r"[.!?]+").to_numpy(),
        }
    )


def simulate_drift(features: pd.DataFrame) -> pd.DataFrame:
    drifted = features.copy()
    drifted["ticket_character_count"] = (
        drifted["ticket_character_count"] * 1.5
    ).round().astype(int)
    drifted["ticket_word_count"] = (
        drifted["ticket_word_count"] * 1.4
    ).round().astype(int)
    return drifted


def generate_report(
    data_path: Path,
    report_path: Path,
    summary_path: Path,
    random_state: int = RANDOM_STATE,
) -> None:
    data = pd.read_csv(data_path, usecols=["ticket", "category"])
    validate_data(data)
    reference, production_sample = train_test_split(
        data,
        test_size=0.2,
        random_state=random_state,
        stratify=data["category"],
    )
    reference_features = build_drift_features(reference)
    production_features = simulate_drift(build_drift_features(production_sample))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation = Report([DataDriftPreset()]).run(
        reference_data=reference_features,
        current_data=production_features,
    )
    evaluation.save_html(str(report_path))
    summary_path.write_text(
        json.dumps(
            {
                "data_source": str(data_path.relative_to(PROJECT_ROOT))
                if data_path.is_relative_to(PROJECT_ROOT)
                else data_path.name,
                "reference_rows": len(reference_features),
                "simulated_production_rows": len(production_features),
                "random_state": random_state,
                "simulation": {
                    "ticket_character_count_multiplier": 1.5,
                    "ticket_word_count_multiplier": 1.4,
                },
                "reported_columns": list(reference_features.columns),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    generate_report(
        data_path=args.data_path,
        report_path=args.report_path,
        summary_path=args.summary_path,
        random_state=args.random_state,
    )
    print(f"Drift report: {args.report_path}")
    print(f"Summary: {args.summary_path}")


if __name__ == "__main__":
    main()
