"""The RAG pipeline — ties retrieval and generation into one object.

This is the answering layer's public surface: index documents once, then ask
questions. It holds an embedder, a vector store, and a generator, and produces
the (Q, C, A) triple that the evaluation layer (later phases) consumes.
"""

from __future__ import annotations

from dataclasses import dataclass

from energy_rag.embeddings.embedder import Embedder
from energy_rag.generation.generator import GeneratedAnswer, Generator
from energy_rag.ingestion.chunker import chunk_document
from energy_rag.ingestion.parser import parse_document
from energy_rag.retrieval.vector_store import RetrievedChunk, VectorStore


@dataclass
class RagResult:
    """The full result of answering one question: the (Q, C, A) triple.

    Attributes:
        question: The question asked (Q).
        chunks: The retrieved context (C).
        generated: The generated answer and its metadata (A).
    """

    question: str
    chunks: list[RetrievedChunk]
    generated: GeneratedAnswer


class RagPipeline:
    """Retrieve-then-generate pipeline over a vector store.

    Args:
        embedder: Turns text into vectors (for chunks and queries).
        store: Holds chunk vectors and serves similarity search.
        generator: Writes the grounded answer from retrieved chunks.
    """

    def __init__(self, embedder: Embedder, store: VectorStore, generator: Generator) -> None:
        self._embedder = embedder
        self._store = store
        self._generator = generator

    def index_document(
        self,
        path: str,
        category: str | None = None,
        doc_date: str | None = None,
        chunk_size: int = 512,
        overlap: int = 64,
    ) -> int:
        """Parse, chunk, embed, and store one document.

        Returns the number of chunks stored.
        """
        # Skip re-embedding a document that's already indexed (token efficiency).
        if hasattr(self._store, "has_document") and self._store.has_document(str(path)):
            return 0
        parsed = parse_document(path)
        chunks = chunk_document(parsed, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0
        for c in chunks:
            c.category = category
            c.doc_date = doc_date
        vectors = self._embedder.embed_texts([c.text for c in chunks])
        self._store.add(chunks, vectors)
        return len(chunks)

    def answer(
        self, question: str, top_k: int = 5, categories: list[str] | None = None
    ) -> RagResult:
        """Answer a question: embed it, retrieve chunks, generate an answer.

        Produces the (Q, C, A) triple.
        """
        query_vector = self._embedder.embed_query(question)
        chunks = self._store.query(query_vector, top_k=top_k, categories=categories)
        generated = self._generator.generate(question, chunks)
        return RagResult(question=question, chunks=chunks, generated=generated)
