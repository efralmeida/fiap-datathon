import unittest

from app.privacy import mask_personal_data


class MaskPersonalDataTests(unittest.TestCase):
    def test_masks_common_brazilian_identifiers_and_contact_details(self) -> None:
        text = (
            "Fale com ana.silva@example.com, CPF 123.456.789-09 "
            "ou telefone (11) 91234-5678."
        )

        masked = mask_personal_data(text)

        self.assertEqual(
            masked,
            "Fale com [EMAIL], CPF [CPF] ou telefone [TELEFONE].",
        )

    def test_preserves_text_without_supported_patterns(self) -> None:
        text = "O roteador não conecta à internet."

        self.assertEqual(mask_personal_data(text), text)


if __name__ == "__main__":
    unittest.main()
