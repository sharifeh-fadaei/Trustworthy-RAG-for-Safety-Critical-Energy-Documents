"""Tests for merging and deduplicating questions (Phase 3)."""

from energy_rag.testset.merge import merge_questions, normalize
from energy_rag.testset.question_gen import GeneratedQuestion


def _q(text: str, model: str, chunk: int = 0) -> GeneratedQuestion:
    return GeneratedQuestion(text, "single_fact", model, "multi_llm", chunk)


def test_normalize_ignores_punctuation_and_case() -> None:
    assert normalize("What is X?") == normalize("what is x")


def test_duplicate_across_models_merges_with_agreement() -> None:
    qs = [_q("What is X?", "model_a"), _q("what is x", "model_b")]
    merged = merge_questions(qs)
    assert len(merged) == 1
    assert merged[0].agreement == 2
    assert merged[0].source_models == {"model_a", "model_b"}


def test_unique_questions_kept_separately() -> None:
    qs = [_q("What is X?", "model_a"), _q("What is Y?", "model_b")]
    merged = merge_questions(qs)
    assert len(merged) == 2


def test_sorted_by_agreement_desc() -> None:
    qs = [
        _q("unique", "model_a"),
        _q("shared", "model_a"),
        _q("shared", "model_b"),
    ]
    merged = merge_questions(qs)
    assert merged[0].agreement == 2  # high-confidence core first
    assert merged[0].question == "shared"


def test_same_model_twice_is_agreement_one() -> None:
    qs = [_q("repeat", "model_a"), _q("repeat", "model_a")]
    merged = merge_questions(qs)
    assert merged[0].agreement == 1  # agreement counts distinct models
