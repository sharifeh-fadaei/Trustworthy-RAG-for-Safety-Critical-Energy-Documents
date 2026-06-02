"""Tests for question generation (Phase 3). LLM mocked — no API."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from energy_rag.testset.question_gen import (
    OpenRouterQuestionGenerator,
    _parse_questions_json,
)


def test_parse_plain_json() -> None:
    raw = '{"questions":[{"question":"What is X?","type":"single_fact"}]}'
    pairs = _parse_questions_json(raw)
    assert pairs == [("What is X?", "single_fact")]


def test_parse_fenced_json() -> None:
    raw = '```json\n{"questions":[{"question":"Q?","type":"numerical"}]}\n```'
    assert _parse_questions_json(raw)[0] == ("Q?", "numerical")


def test_unknown_type_falls_back() -> None:
    raw = '{"questions":[{"question":"Q?","type":"weird_type"}]}'
    assert _parse_questions_json(raw)[0][1] == "single_fact"


def test_parse_bad_json_raises() -> None:
    with pytest.raises(ValueError):
        _parse_questions_json("nonsense")


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        OpenRouterQuestionGenerator(model="x")


def test_empty_chunk_returns_nothing() -> None:
    gen = OpenRouterQuestionGenerator(model="openai/gpt-4o", api_key="test-key")
    assert gen.generate("", chunk_index=0) == []


def test_generate_stamps_provenance() -> None:
    gen = OpenRouterQuestionGenerator(model="openai/gpt-4o", api_key="test-key")
    gen._client.chat.completions.create = MagicMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"questions":[{"question":"Q?","type":"single_fact"}]}'
                    )
                )
            ]
        )
    )
    out = gen.generate("passage", chunk_index=7, n=1)
    assert out[0].source_model == "openai/gpt-4o"
    assert out[0].source_channel == "multi_llm"
    assert out[0].source_chunk_index == 7
