"""Tests for the generator (step 5). LLM client mocked — no API calls."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from energy_rag.generation.generator import (
    REFUSAL_TEXT,
    OpenRouterGenerator,
    build_context_block,
)
from energy_rag.retrieval.vector_store import RetrievedChunk


def _chunk(text: str, idx: int) -> RetrievedChunk:
    return RetrievedChunk(text=text, source_path="rfg.md", chunk_index=idx, distance=0.3)


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        OpenRouterGenerator()


def test_context_block_numbers_from_one() -> None:
    block = build_context_block([_chunk("a", 5), _chunk("b", 9)])
    assert "[1]" in block
    assert "[2]" in block
    assert "chunk 5" in block


def test_empty_chunks_refuses_without_api_call() -> None:
    gen = OpenRouterGenerator(api_key="test-key")
    result = gen.generate("anything", [])
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    assert result.prompt_tokens == 0


def test_generate_returns_answer_and_tokens() -> None:
    gen = OpenRouterGenerator(api_key="test-key")
    gen._client.chat.completions.create = MagicMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer text [1]."))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=15),
        )
    )
    result = gen.generate("q", [_chunk("ctx", 1)])
    assert result.answer == "Answer text [1]."
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 15
    assert result.refused is False


def test_detects_refusal_from_model() -> None:
    gen = OpenRouterGenerator(api_key="test-key")
    gen._client.chat.completions.create = MagicMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=REFUSAL_TEXT))],
            usage=SimpleNamespace(prompt_tokens=80, completion_tokens=10),
        )
    )
    result = gen.generate("q", [_chunk("ctx", 1)])
    assert result.refused is True
