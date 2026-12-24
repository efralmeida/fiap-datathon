import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


class PredictionAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_context.__exit__(None, None, None)

    def test_prediction_matches_model(self) -> None:
        ticket = "The router does not connect to the internet."
        response = self.client.post("/predict", json={"ticket": ticket})
        self.assertEqual(response.status_code, 200)
        model = app.state.model
        probabilities = model.predict_proba([ticket])[0]
        index = int(probabilities.argmax())
        self.assertEqual(response.json()["category"], str(model.classes_[index]))
        self.assertAlmostEqual(response.json()["confidence"], float(probabilities[index]))
        self.assertGreaterEqual(response.json()["confidence"], 0)
        self.assertLessEqual(response.json()["confidence"], 1)

    def test_rejects_invalid_tickets(self) -> None:
        for payload in (
            {},
            {"ticket": ""},
            {"ticket": "  "},
            {"ticket": "a" * 1001},
            {"ticket": " " + "a" * 1000},
            {"ticket": 5},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)

    def test_accepts_maximum_length(self) -> None:
        self.assertEqual(
            self.client.post("/predict", json={"ticket": "a" * 1000}).status_code,
            200,
        )


class StartupTests(unittest.TestCase):
    def test_missing_model_fails_startup(self) -> None:
        with patch("app.main.MODEL_PATH", Path("missing-model.joblib")):
            with self.assertRaisesRegex(FileNotFoundError, "Modelo não encontrado"):
                with TestClient(app):
                    pass


if __name__ == "__main__":
    unittest.main()
