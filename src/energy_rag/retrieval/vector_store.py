"""Vector store — step 4 of the pipeline, now carrying page/article metadata.

Stores chunk vectors and, given a query vector, returns the most similar chunks.
Each retrieved chunk now carries its page number and article, so citations can
point to a real location in the document.

Interface-first: callers depend on the VectorStore protocol, not on Chroma, so
Chroma can be swapped for Qdrant later without touching the rest of the system.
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
        source_path: Document the chunk came from (for citations).
        chunk_index: The chunk's position in its source document.
        distance: Similarity distance from the query (lower = more similar).
        page_number: PDF page the chunk came from, if known.
        article: Article/section the chunk falls under, if known.
    """

    text: str
    source_path: str
    chunk_index: int
    distance: float
    page_number: int | None = None
    article: str | None = None
    category: str | None = None
    doc_date: str | None = None

    def citation(self) -> str:
        """A human-readable citation, e.g. 'rfg.pdf, Article 13, page 22'."""
        doc = self.source_path.split("/")[-1]
        parts = [doc]
        if self.article:
            parts.append(f"Article {self.article}")
        if self.page_number is not None:
            parts.append(f"page {self.page_number}")
        return ", ".join(parts)


class VectorStore(Protocol):
    """Interface every vector store must satisfy."""

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks alongside their vectors."""
        ...

    def query(
        self,
        query_vector: list[float],
        top_k: int,
        categories: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top_k chunks most similar to the query vector."""
        ...


class ChromaVectorStore:
    """Vector store backed by Chroma, persisted to a local directory.

    Args:
        collection_name: Name of the Chroma collection.
        persist_dir: Folder for Chroma's data. If None, in-memory only (tests).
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
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks and their vectors.

        Stable ids ("<source_path>:<index>") mean re-adding a chunk updates it
        rather than duplicating. Page/article ride along as metadata.

        Raises:
            ValueError: If chunks and vectors differ in length.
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
            metadatas=[
                {
                    "source_path": c.source_path,
                    "chunk_index": c.index,
                    # Chroma metadata can't hold None; use sentinels and decode on read.
                    "page_number": c.page_number if c.page_number is not None else -1,
                    "article": c.article if c.article is not None else "",
                    "category": c.category if c.category is not None else "",
                    "doc_date": c.doc_date if c.doc_date is not None else "",
                }
                for c in chunks
            ],
        )

    def query(
        self,
        query_vector: list[float],
        top_k: int = 5,
        categories: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks to the query vector.

        If categories is given, only chunks whose document category is in that
        list are searched (e.g. ["regulation"] to restrict to regulations).
        """
        where = {"category": {"$in": categories}} if categories else None
        result = self._collection.query(
            query_embeddings=cast(Any, [query_vector]),
            n_results=top_k,
            where=cast(Any, where),
        )

        documents = result["documents"][0] if result["documents"] else []
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []

        retrieved: list[RetrievedChunk] = []
        for text, meta, dist in zip(documents, metadatas, distances, strict=True):
            page_raw = int(str(meta.get("page_number", -1)))
            article_raw = str(meta.get("article", ""))
            retrieved.append(
                RetrievedChunk(
                    text=text,
                    source_path=str(meta["source_path"]),
                    chunk_index=int(str(meta["chunk_index"])),
                    distance=float(dist),
                    page_number=page_raw if page_raw >= 0 else None,
                    article=article_raw or None,
                    category=str(meta.get("category", "")) or None,
                    doc_date=str(meta.get("doc_date", "")) or None,
                )
            )
        return retrieved

    def count(self) -> int:
        """Return how many chunks are currently stored."""
        return self._collection.count()

    def has_document(self, source_path: str) -> bool:
        """True if any chunk from this document is already stored.

        Used to skip re-embedding a document that's already indexed — important
        for token efficiency with large documents.
        """
        got = self._collection.get(where={"source_path": source_path}, limit=1)
        ids = got.get("ids") or []
        return len(ids) > 0
