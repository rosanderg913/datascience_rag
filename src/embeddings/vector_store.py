from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from src.embeddings.chunker import ArticleChunk


class FAISSVectorStore:
    """
    Exact cosine-similarity search via IndexFlatIP on L2-normalized vectors.

    Scale notes:
        50k articles × ~5 chunks = ~250k vectors @ 384-dim ≈ 370 MB RAM.
        Exact search queries in <100 ms at that scale — no approximation needed.

        SCHOOL upgrade path if scaling beyond 1M vectors:
            Replace IndexFlatIP with IndexHNSWFlat:
            >>> self.index = faiss.IndexHNSWFlat(embedding_dim, 32)

        SCHOOL GPU acceleration:
            >>> res = faiss.StandardGpuResources()
            >>> self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
    """

    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.chunks: List[ArticleChunk] = []

    def add(self, chunks: List[ArticleChunk], embeddings: np.ndarray) -> None:
        assert embeddings.shape == (len(chunks), self.embedding_dim), (
            f"Shape mismatch: {embeddings.shape} vs ({len(chunks)}, {self.embedding_dim})"
        )
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: np.ndarray,   # shape (1, dim) or (dim,), L2-normalized
        top_k: int = 50,
    ) -> List[Tuple[ArticleChunk, float]]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding[np.newaxis, :]
        scores, indices = self.index.search(query_embedding, top_k)
        return [
            (self.chunks[i], float(s))
            for s, i in zip(scores[0], indices[0])
            if i != -1
        ]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        with open(d / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(d / "meta.json", "w") as f:
            json.dump(
                {"embedding_dim": self.embedding_dim, "num_chunks": len(self.chunks)},
                f,
            )
        print(f"Saved {len(self.chunks):,} chunks to {d}/")

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        d = Path(directory)
        with open(d / "meta.json") as f:
            meta = json.load(f)
        store = cls(embedding_dim=meta["embedding_dim"])
        store.index = faiss.read_index(str(d / "index.faiss"))
        with open(d / "chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        print(f"Loaded {len(store.chunks):,} chunks from {d}/")
        return store
