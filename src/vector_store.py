"""FAISS vector store for local RAG retrieval."""

from dataclasses import dataclass

import faiss
import numpy as np

from src.text_splitter import TextChunk


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk and its similarity score."""

    chunk: TextChunk
    score: float


class FaissVectorStore:
    """A minimal FAISS IndexFlatIP wrapper."""

    def __init__(self, embedding_dim: int):
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.chunks: list[TextChunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[TextChunk]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("embeddings and chunks must have the same length")
        if len(chunks) == 0:
            return

        vectors = embeddings.astype(np.float32)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self.index.ntotal == 0:
            return []

        query = query_embedding.astype(np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query, k)

        results: list[SearchResult] = []
        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue
            results.append(SearchResult(chunk=self.chunks[int(index)], score=float(score)))

        return results


def build_vector_store(chunks: list[TextChunk], embeddings: np.ndarray) -> FaissVectorStore:
    """Build an in-memory FAISS store from chunks and embeddings."""
    if len(chunks) == 0:
        raise ValueError("Cannot build a vector store with no chunks")
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2D array")

    store = FaissVectorStore(embedding_dim=embeddings.shape[1])
    store.add(embeddings, chunks)
    return store

