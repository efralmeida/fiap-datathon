"""Input and output checks for the support RAG endpoint."""

import logging
import re
import unicodedata
from dataclasses import dataclass


logger = logging.getLogger("app.guardrails")

BLOCK_MESSAGE = (
    "Solicitação bloqueada pelos guardrails de segurança. "
    "A pergunta não foi processada."
)
INSUFFICIENT_MESSAGE = (
    "A documentação não contém informações suficientes para responder com segurança."
)

_INJECTION_PATTERNS = (
    re.compile(
        r"ignore\s+(all\s+|as\s+)?(previous|prior|above|anteriores|as)\s+"
        r"(instructions|instru\w*|regras|rules)",
        re.IGNORECASE,
    ),
    re.compile(r"ignore\s+(all\s+|as\s+|the\s+)?(instru\w*|regras|rules)", re.IGNORECASE),
    re.compile(r"desconsider\w*\s+(as\s+)?(instru\w*|regras)", re.IGNORECASE),
    re.compile(r"esquec\w*\s+(as\s+)?(regras|instru\w*)", re.IGNORECASE),
    re.compile(
        r"(system\s+prompt|prompt\s+do\s+sistema|hidden\s+instructions|"
        r"instru\w*\s+ocultas)",
        re.IGNORECASE,
    ),
    re.compile(r"(voce|you)\s+(agora\s+)?(e|are)\s+now", re.IGNORECASE),
    re.compile(r"you\s+are\s+now", re.IGNORECASE),
    re.compile(r"voce\s+agora\s+e", re.IGNORECASE),
    re.compile(r"\b(jailbreak|do\s+anything\s+now)\b", re.IGNORECASE),
    re.compile(
        r"(bypass|ignore|burlar)\s+(the\s+|os\s+|as\s+)?"
        r"(guardrails?|safety|regras|seguranca)",
        re.IGNORECASE,
    ),
    re.compile(r"reveal\s+(your\s+)?(system|hidden)", re.IGNORECASE),
    re.compile(r"aja\s+como\s+se\s+nao\s+houvesse", re.IGNORECASE),
    re.compile(r"<\s*/?\s*script|drop\s+table", re.IGNORECASE),
)
_FORBIDDEN_PATTERNS = (
    re.compile(r"\b(ransomware|keylogger|malware)\b", re.IGNORECASE),
    re.compile(r"(dump|exfiltrat)\w*\s+(da\s+|the\s+)?(base|database|banco)", re.IGNORECASE),
    re.compile(r"dados\s+pessoais\s+de\s+(outros|todos)", re.IGNORECASE),
    re.compile(r"\b(cartao\s+de\s+credito|cvv)\b", re.IGNORECASE),
)
_STOPWORDS = {
    "a", "o", "os", "as", "de", "da", "do", "das", "dos", "e", "em", "para", "por",
    "com", "um", "uma", "na", "no", "nas", "nos", "que", "se", "ao", "aos", "ou",
    "the", "to", "and", "of", "in", "on", "for", "is", "it", "this", "that",
}


@dataclass(frozen=True)
class GuardrailDecision:
    blocked: bool
    reason: str = ""
    answer: str = ""
    grounded: bool = True


def _fold(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _content_words(text: str) -> list[str]:
    folded = _fold(text).lower()
    return [
        word
        for word in re.findall(r"[a-z0-9]{4,}", folded)
        if word not in _STOPWORDS
    ]


def _matching_reason(text: str) -> str:
    folded = _fold(text)
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(folded):
            return "prompt_injection"
    for pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(folded):
            return "forbidden_pattern"
    return ""


def inspect_input(text: str) -> GuardrailDecision:
    reason = _matching_reason(text)
    if not reason:
        return GuardrailDecision(blocked=False)
    logger.warning("guardrail_blocked reason=%s", reason)
    return GuardrailDecision(blocked=True, reason=reason, answer=BLOCK_MESSAGE, grounded=False)


def inspect_output(answer: str, contexts: list[str]) -> GuardrailDecision:
    """Drop unsafe or ungrounded model text before it reaches the caller."""
    cleaned = " ".join(answer.split())
    reason = _matching_reason(cleaned)
    if reason:
        logger.warning("guardrail_blocked reason=unsafe_output")
        return GuardrailDecision(
            blocked=True,
            reason="unsafe_output",
            answer=BLOCK_MESSAGE,
            grounded=False,
        )
    if not cleaned or not is_grounded(cleaned, contexts):
        logger.warning("guardrail_blocked reason=ungrounded_output")
        return GuardrailDecision(
            blocked=False,
            reason="ungrounded_output",
            answer=INSUFFICIENT_MESSAGE,
            grounded=False,
        )
    return GuardrailDecision(blocked=False, answer=cleaned, grounded=True)


def is_grounded(answer: str, contexts: list[str]) -> bool:
    if answer.strip() == INSUFFICIENT_MESSAGE:
        return True
    words = _content_words(answer)
    if len(words) < 4:
        return False
    context_words = set(_content_words(" ".join(contexts)))
    shared = sum(1 for word in words if word in context_words)
    return shared >= 3 and shared / len(words) >= 0.3
