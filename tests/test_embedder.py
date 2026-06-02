"""Tests for the embedder (ingestion step 3).

The OpenAI client is mocked so these tests verify our logic — ordering, empty
input, key handling — without making real API calls or needing a key.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from energy_rag.embeddings.embedder import OpenRouterEmbedder


def _fake_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(embedding=v) for v in vectors])


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        OpenRouterEmbedder()


def test_embed_texts_empty_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = OpenRouterEmbedder(api_key="test-key")
    assert embedder.embed_texts([]) == []


def test_embed_texts_preserves_order(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = OpenRouterEmbedder(api_key="test-key")
    embedder._client.embeddings.create = MagicMock(  # type: ignore[method-assign]
        return_value=_fake_response([[0.1, 0.2], [0.3, 0.4]])
    )
    result = embedder.embed_texts(["first", "second"])
    assert result == [[0.1, 0.2], [0.3, 0.4]]


def test_embed_query_returns_single_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = OpenRouterEmbedder(api_key="test-key")
    embedder._client.embeddings.create = MagicMock(  # type: ignore[method-assign]
        return_value=_fake_response([[0.5, 0.6, 0.7]])
    )
    assert embedder.embed_query("hello") == [0.5, 0.6, 0.7]
