"""Load support PDFs, split them into page chunks and index them in FAISS."""

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader

from rag.embeddings import TfidfEmbedder


@dataclass(frozen=True)
class Chunk:
    document: str
    page: int
    text: str


def load_pdf_chunks(directory: Path) -> list[Chunk]:
    """Extract one chunk per non-empty PDF page."""
    paths = sorted(directory.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(
            f"Nenhum PDF encontrado em {directory}. "
            "Execute python scripts/build_manuals.py."
        )
    chunks: list[Chunk] = []
    for path in paths:
        reader = PdfReader(str(path))
        for number, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if text:
                chunks.append(Chunk(document=path.name, page=number, text=text))
    if not chunks:
        raise ValueError(f"Os PDFs em {directory} nao contem texto extraivel.")
    return chunks


def build_index(chunks: list[Chunk]) -> tuple[TfidfEmbedder, faiss.Index, list[Chunk]]:
    embedder = TfidfEmbedder()
    vectors = embedder.fit_transform([chunk.text for chunk in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    return embedder, index, chunks
