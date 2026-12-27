import re


_EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
_CPF_PATTERN = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")
_BRAZILIAN_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?55\s*)?\(?\d{2}\)?[\s.-]*(?:9?\d{4})[\s.-]?\d{4}(?!\w)"
)


def mask_personal_data(text: str) -> str:
    """Mask common Brazilian contact and identity formats before external sharing."""
    masked = _EMAIL_PATTERN.sub("[EMAIL]", text)
    masked = _CPF_PATTERN.sub("[CPF]", masked)
    return _BRAZILIAN_PHONE_PATTERN.sub("[TELEFONE]", masked)
