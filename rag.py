from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Iterable

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader

EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 850
CHUNK_OVERLAP = 150


@dataclass
class DocumentChunk:
    text: str
    source: str
    page: int


@dataclass
class VectorStore:
    index: faiss.IndexFlatIP
    chunks: list[DocumentChunk]


def split_text(
    text: str,
    source: str,
    page: int = 1,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[DocumentChunk] = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(DocumentChunk(text=piece, source=source, page=page))
        if end >= len(cleaned):
            break
        start += step
    return chunks


def load_uploaded_files(files: Iterable) -> list[DocumentChunk]:
    all_chunks: list[DocumentChunk] = []
    for uploaded in files:
        name = uploaded.name
        raw = uploaded.getvalue()
        lower = name.lower()

        if lower.endswith(".pdf"):
            reader = PdfReader(BytesIO(raw))
            for idx, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                all_chunks.extend(split_text(page_text, source=name, page=idx))
        elif lower.endswith(".txt") or lower.endswith(".md"):
            text = raw.decode("utf-8", errors="replace")
            all_chunks.extend(split_text(text, source=name, page=1))

    return all_chunks


def _embed_texts(client: OpenAI, texts: list[str]) -> np.ndarray:
    vectors: list[list[float]] = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)

    arr = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(arr)
    return arr


def build_index(client: OpenAI, chunks: list[DocumentChunk]) -> VectorStore:
    if not chunks:
        raise ValueError("No extractable text found in the uploaded files.")

    embeddings = _embed_texts(client, [c.text for c in chunks])
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return VectorStore(index=index, chunks=chunks)


def retrieve_top_k(
    client: OpenAI,
    store: VectorStore,
    query: str,
    top_k: int = 4,
) -> list[tuple[DocumentChunk, float]]:
    if not query.strip() or not store.chunks:
        return []

    query_vec = _embed_texts(client, [query])
    k = min(top_k, len(store.chunks))
    scores, indices = store.index.search(query_vec, k)

    results: list[tuple[DocumentChunk, float]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append((store.chunks[int(idx)], float(score)))
    return results
