"""Vector store — step 4 of the pipeline.

Stores chunk vectors and, given a query vector, returns the most similar chunks.
This is the engine behind retrieval: closest vectors mean closest in meaning.

The design is interface-first. Callers depend on the `VectorStore` protocol, not
on Chroma. Chroma is the local development store; swapping to Qdrant for
production later means adding one new class, not changing the rest of the system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast

import chromadb

from energy_rag.ingestion.chunker import Chunk


@dataclass
class RetrievedChunk:
    """A chunk returned from a similarity search, with its distance score.

    Attributes:
        text: The chunk's text.
        source_path: Where the chunk's document came from (for citations).
        chunk_index: The chunk's position in its source document.
        distance: Similarity distance from the query (lower = more similar).
    """

    text: str
    source_path: str
    chunk_index: int
    distance: float


class VectorStore(Protocol):
    """Interface every vector store must satisfy.

    The rest of the system depends on these two methods only, so the underlying
    store (Chroma, Qdrant, ...) can change without touching anything else.
    """

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks alongside their vectors."""
        ...

    def query(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the top_k chunks most similar to the query vector."""
        ...


class ChromaVectorStore:
    """Vector store backed by Chroma, persisted to a local directory.

    Args:
        collection_name: Name of the Chroma collection to use.
        persist_dir: Folder on disk where Chroma stores its data. If None,
            the store is in-memory only (useful for tests).
    """

    def __init__(
        self,
        collection_name: str = "energy_docs",
        persist_dir: str | None = "chroma",
    ) -> None:
        if persist_dir is None:
            self._client = chromadb.EphemeralClient()
        else:
            self._client = chromadb.PersistentClient(path=persist_dir)
        # Cosine distance suits text embeddings better than the default L2.
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks and their vectors.

        Each chunk gets a stable id of the form "<source_path>:<index>" so the
        same chunk added twice updates rather than duplicates.

        Raises:
            ValueError: If the number of chunks and vectors differ.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks ({len(chunks)}) and vectors ({len(vectors)}) must match in length"
            )
        if not chunks:
            return

        self._collection.upsert(
            ids=[f"{c.source_path}:{c.index}" for c in chunks],
            embeddings=cast(Any, vectors),
            documents=[c.text for c in chunks],
            metadatas=[{"source_path": c.source_path, "chunk_index": c.index} for c in chunks],
        )

    def query(self, query_vector: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks to the query vector."""
        result = self._collection.query(
            query_embeddings=cast(Any, [query_vector]),
            n_results=top_k,
        )

        documents = result["documents"][0] if result["documents"] else []
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []

        retrieved: list[RetrievedChunk] = []
        for text, meta, dist in zip(documents, metadatas, distances, strict=True):
            retrieved.append(
                RetrievedChunk(
                    text=text,
                    source_path=str(meta["source_path"]),
                    chunk_index=int(str(meta["chunk_index"])),
                    distance=float(dist),
                )
            )
        return retrieved

    def count(self) -> int:
        """Return how many chunks are currently stored."""
        return self._collection.count()
