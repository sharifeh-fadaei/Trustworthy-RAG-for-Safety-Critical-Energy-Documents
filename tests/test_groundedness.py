"""Tests for the LLM-judge groundedness check (Phase 2). LLM mocked — no API."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from energy_rag.evaluation.groundedness.llm_judge import (
    ClaimVerdict,
    LLMJudgeGroundedness,
    _parse_judge_json,
    score_from_claims,
)


def test_score_fraction_supported() -> None:
    claims = [
        ClaimVerdict("a", True, ""),
        ClaimVerdict("b", False, ""),
        ClaimVerdict("c", True, ""),
    ]
    assert score_from_claims(claims) == pytest.approx(2 / 3)


def test_score_empty_is_one() -> None:
    assert score_from_claims([]) == 1.0


def test_parse_plain_json() -> None:
    raw = '{"claims":[{"claim":"x","supported":true,"reason":"r"}]}'
    verdicts = _parse_judge_json(raw)
    assert len(verdicts) == 1
    assert verdicts[0].supported is True


def test_parse_fenced_json() -> None:
    raw = '```json\n{"claims":[{"claim":"y","supported":false,"reason":"r"}]}\n```'
    verdicts = _parse_judge_json(raw)
    assert verdicts[0].supported is False


def test_parse_bad_json_raises() -> None:
    with pytest.raises(ValueError):
        _parse_judge_json("not json")


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        LLMJudgeGroundedness()


def test_empty_answer_scores_one() -> None:
    judge = LLMJudgeGroundedness(api_key="test-key")
    result = judge.check("", "some context")
    assert result.score == 1.0
    assert result.claims == []
    assert result.prompt_tokens == 0


def test_full_check_mixed_claims() -> None:
    judge = LLMJudgeGroundedness(api_key="test-key")
    judge._client.chat.completions.create = MagicMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"claims":['
                            '{"claim":"supported one","supported":true,"reason":"r"},'
                            '{"claim":"made up one","supported":false,"reason":"r"}]}'
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=40),
        )
    )
    result = judge.check(answer="a", context="c")
    assert result.score == 0.5
    assert len(result.claims) == 2
    assert result.prompt_tokens == 200
