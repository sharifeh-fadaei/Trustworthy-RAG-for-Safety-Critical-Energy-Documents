"""Tests for the chunker (ingestion step 2)."""

import pytest

from energy_rag.ingestion.chunker import Chunk, chunk_text


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("", source_path="t.md") == []


def test_chunks_carry_source_path() -> None:
    text = " ".join(f"w{i}" for i in range(50))
    chunks = chunk_text(text, source_path="rfg.md", chunk_size=20, overlap=5)
    assert all(c.source_path == "rfg.md" for c in chunks)


def test_chunks_are_indexed_in_order() -> None:
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_text(text, source_path="t.md", chunk_size=50, overlap=10)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_returns_chunk_objects() -> None:
    chunks = chunk_text("hello world here", source_path="t.md", chunk_size=10, overlap=2)
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.token_count > 0 for c in chunks)


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c", source_path="t.md", chunk_size=10, overlap=10)


def test_invalid_chunk_size_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c", source_path="t.md", chunk_size=0)
