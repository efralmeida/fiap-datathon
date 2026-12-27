import unittest

import pandas as pd

from scripts.drift_report import build_drift_features, simulate_drift, validate_data


class DriftFeaturesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = pd.DataFrame(
            {
                "ticket": ["Router offline. Please help.", "Billing question"],
                "category": ["Technical Support", "Billing and Payments"],
            }
        )

    def test_features_do_not_retain_ticket_text(self) -> None:
        features = build_drift_features(self.data)

        self.assertEqual(
            list(features.columns),
            [
                "category",
                "ticket_character_count",
                "ticket_word_count",
                "ticket_sentence_count",
            ],
        )
        self.assertFalse(features.isin(self.data["ticket"]).any().any())

    def test_simulation_is_repeatable_and_does_not_change_reference(self) -> None:
        reference = build_drift_features(self.data)
        original = reference.copy(deep=True)

        first = simulate_drift(reference)
        second = simulate_drift(reference)

        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(reference, original)
        self.assertTrue(
            (first["ticket_word_count"] > reference["ticket_word_count"]).all()
        )

    def test_rejects_missing_required_columns(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_data(pd.DataFrame({"ticket": ["A ticket"]}))


if __name__ == "__main__":
    unittest.main()
