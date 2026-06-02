"""Tests for the Chroma vector store (step 4). Uses in-memory store + fake vectors."""

import uuid

import pytest

from energy_rag.ingestion.chunker import Chunk
from energy_rag.retrieval.vector_store import ChromaVectorStore, RetrievedChunk


def _store() -> ChromaVectorStore:
    return ChromaVectorStore(collection_name=f"test_{uuid.uuid4().hex}", persist_dir=None)


def _chunks() -> list[Chunk]:
    return [
        Chunk(text="about cats", index=0, token_count=2, source_path="doc.md"),
        Chunk(text="about finance", index=1, token_count=2, source_path="doc.md"),
    ]


def test_add_and_count() -> None:
    store = _store()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    assert store.count() == 2


def test_query_returns_closest_first() -> None:
    store = _store()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    results = store.query([1.0, 0.0], top_k=2)
    assert results[0].text == "about cats"
    assert isinstance(results[0], RetrievedChunk)


def test_query_respects_top_k() -> None:
    store = _store()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    assert len(store.query([1.0, 0.0], top_k=1)) == 1


def test_mismatched_lengths_raise() -> None:
    store = _store()
    with pytest.raises(ValueError):
        store.add(_chunks(), [[1.0, 0.0]])


def test_empty_add_is_noop() -> None:
    store = _store()
    store.add([], [])
    assert store.count() == 0


def test_reattach_does_not_duplicate() -> None:
    store = _store()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    assert store.count() == 2


def test_retrieved_chunk_carries_metadata() -> None:
    store = _store()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    r = store.query([1.0, 0.0], top_k=1)[0]
    assert r.source_path == "doc.md"
    assert r.chunk_index == 0
