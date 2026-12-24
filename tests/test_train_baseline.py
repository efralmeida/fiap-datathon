import unittest

import pandas as pd

from training.train_baseline import validate_data


class ValidateDataTests(unittest.TestCase):
    def test_accepts_required_columns(self) -> None:
        df = pd.DataFrame(
            {
                "ticket": ["O roteador não conecta"],
                "category": ["Technical Support"],
            }
        )

        validate_data(df)

    def test_rejects_missing_columns(self) -> None:
        df = pd.DataFrame({"ticket": ["Problema"]})

        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_data(df)

    def test_rejects_empty_ticket(self) -> None:
        df = pd.DataFrame(
            {"ticket": [""], "category": ["Technical Support"]}
        )

        with self.assertRaisesRegex(ValueError, "empty text"):
            validate_data(df)

    def test_rejects_empty_category(self) -> None:
        df = pd.DataFrame({"ticket": ["Problema"], "category": [""]})

        with self.assertRaisesRegex(ValueError, "empty labels"):
            validate_data(df)


if __name__ == "__main__":
    unittest.main()
