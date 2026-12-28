"""Retrieve the manual chunks closest to a support question."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.embeddings import TfidfEmbedder
from rag.ingest import Chunk, build_index, load_pdf_chunks


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class FaissRetriever:
    def __init__(self, embedder: TfidfEmbedder, index, chunks: list[Chunk]) -> None:
        self.embedder = embedder
        self.index = index
        self.chunks = chunks

    @classmethod
    def from_pdf_directory(cls, directory: Path) -> "FaissRetriever":
        embedder, index, chunks = build_index(load_pdf_chunks(directory))
        return cls(embedder, index, chunks)

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        if not query.strip() or not self.chunks:
            return []
        vector = np.ascontiguousarray(self.embedder.transform([query]))
        scores, indices = self.index.search(vector, min(top_k, len(self.chunks)))
        hits: list[Hit] = []
        for score, index in zip(scores[0], indices[0]):
            if int(index) < 0:
                continue
            hits.append(Hit(chunk=self.chunks[int(index)], score=float(score)))
        return hits
