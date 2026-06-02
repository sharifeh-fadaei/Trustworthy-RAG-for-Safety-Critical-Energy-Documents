"""Tests for the evaluation runner (Phase 3). All components faked — no API."""

from energy_rag.evaluation.groundedness.llm_judge import ClaimVerdict, GroundednessResult
from energy_rag.evaluation.runner import EvalRecord, EvalReport, _Question, run_evaluation
from energy_rag.generation.generator import GeneratedAnswer
from energy_rag.pipeline import RagResult
from energy_rag.retrieval.vector_store import RetrievedChunk


class FakePipe:
    def answer(self, q: str, top_k: int = 5) -> RagResult:  # type: ignore[no-untyped-def]
        refused = "france" in q.lower()
        ans = "I don't have a document that covers this." if refused else "ans"
        return RagResult(
            question=q,
            chunks=[RetrievedChunk("ctx", "d.md", 0, 0.3)],
            generated=GeneratedAnswer(ans, "gen", 10, 5, refused),
        )


class FakeJudge:
    def check(self, answer: str, context: str) -> GroundednessResult:
        if answer.startswith("I don't have"):
            return GroundednessResult(1.0, [], "judge", 0, 0)
        return GroundednessResult(
            0.5, [ClaimVerdict("a", True, ""), ClaimVerdict("b", False, "")], "judge", 50, 10
        )


def _questions() -> list[_Question]:
    return [
        _Question("What is X?", "single_fact", "multi_llm"),
        _Question("How many volts?", "numerical", "multi_llm"),
        _Question("What is the capital of France?", "single_fact", "adversarial"),
    ]


def test_report_counts() -> None:
    report = run_evaluation(_questions(), FakePipe(), FakeJudge())
    assert report.n == 3


def test_mean_groundedness() -> None:
    report = run_evaluation(_questions(), FakePipe(), FakeJudge())
    assert abs(report.mean_groundedness - (0.5 + 0.5 + 1.0) / 3) < 1e-9


def test_refusal_rate() -> None:
    report = run_evaluation(_questions(), FakePipe(), FakeJudge())
    assert abs(report.refusal_rate - 1 / 3) < 1e-9


def test_by_question_type() -> None:
    report = run_evaluation(_questions(), FakePipe(), FakeJudge())
    by_type = report.by_question_type()
    assert by_type["numerical"] == 0.5
    assert by_type["single_fact"] == 0.75


def test_by_channel() -> None:
    report = run_evaluation(_questions(), FakePipe(), FakeJudge())
    by_channel = report.by_channel()
    assert by_channel["adversarial"] == 1.0
    assert by_channel["multi_llm"] == 0.5


def test_empty_report_safe() -> None:
    report = EvalReport()
    assert report.mean_groundedness == 0.0
    assert report.refusal_rate == 0.0


def test_record_fields_populated() -> None:
    report = run_evaluation(_questions()[:1], FakePipe(), FakeJudge())
    rec = report.records[0]
    assert isinstance(rec, EvalRecord)
    assert rec.n_claims == 2
    assert rec.n_supported == 1
