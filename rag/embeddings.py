"""Local TF-IDF embeddings for the support-manual index."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbedder:
    """Fit and query a normalized TF-IDF space. No external embedding API is used."""

    def __init__(self, vectorizer: TfidfVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=True,
            strip_accents="unicode",
        )

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self._normalize(self.vectorizer.fit_transform(texts).toarray())

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._normalize(self.vectorizer.transform(texts).toarray())

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        dense = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms
