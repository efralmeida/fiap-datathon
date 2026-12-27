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

    def test_validation_messages_and_no_input_echo(self) -> None:
        cases = (
            ({}, "missing", "Campo obrigatório ausente."),
            (
                {"ticket": ""},
                "string_too_short",
                "O texto do chamado não pode estar vazio.",
            ),
            (
                {"ticket": " \t\n"},
                "value_error",
                "O texto do chamado não pode estar vazio.",
            ),
            (
                {"ticket": "a" * 1001},
                "string_too_long",
                "O texto do chamado deve ter no máximo 1000 caracteres.",
            ),
            ({"ticket": None}, "string_type", "O valor deve ser um texto."),
        )
        for payload, error_type, message in cases:
            with self.subTest(error_type=error_type):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(
                    response.json(),
                    {
                        "detail": [
                            {
                                "type": error_type,
                                "loc": ["body", "ticket"],
                                "msg": message,
                            }
                        ]
                    },
                )

    def test_invalid_json_has_safe_message(self) -> None:
        response = self.client.post(
            "/predict",
            content='{"ticket": "private text"',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)
        error = response.json()["detail"][0]
        self.assertEqual(error["type"], "json_invalid")
        self.assertEqual(error["msg"], "O corpo da requisição deve conter JSON válido.")
        self.assertNotIn("private text", response.text)


class StartupTests(unittest.TestCase):
    def test_missing_model_fails_startup(self) -> None:
        with patch("app.main.MODEL_PATH", Path("missing-model.joblib")):
            with self.assertRaisesRegex(FileNotFoundError, "Modelo não encontrado"):
                with TestClient(app):
                    pass


if __name__ == "__main__":
    unittest.main()
