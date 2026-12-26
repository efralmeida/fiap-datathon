import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlflow

from training.train_baseline import log_training_run


class MlflowTrackingTests(unittest.TestCase):
    def test_logs_model_metrics_parameters_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            tracking_uri = f"file:///{(temp_path / 'mlruns').as_posix()}"
            report_path = temp_path / "metrics.json"
            report_path.write_text('{"accuracy": 1.0}', encoding="utf-8")
            model_path = temp_path / "test-model.joblib"
            model_path.write_bytes(b"test model")

            with patch.dict(
                "os.environ",
                {
                    "MLFLOW_TRACKING_URI": tracking_uri,
                    "MLFLOW_EXPERIMENT_NAME": "test-support-ticket-classification",
                    "MLFLOW_ALLOW_FILE_STORE": "true",
                },
            ):
                run_id = log_training_run(
                    parameters={"random_state": 42, "model": "test"},
                    metrics={"accuracy": 1.0, "macro_f1": 1.0},
                    artifacts=(model_path, report_path),
                )

            run = mlflow.get_run(run_id)
            self.assertEqual(run.data.params["random_state"], "42")
            self.assertEqual(run.data.metrics["accuracy"], 1.0)
            artifact_paths = {
                artifact.path
                for artifact in mlflow.MlflowClient(tracking_uri).list_artifacts(run_id)
            }
            self.assertIn("test-model.joblib", artifact_paths)
            self.assertIn("metrics.json", artifact_paths)


if __name__ == "__main__":
    unittest.main()
