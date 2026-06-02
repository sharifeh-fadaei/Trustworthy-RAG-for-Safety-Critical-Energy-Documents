"""Tests for the self-consistency check (Phase 4). Generator + NLI faked."""

from energy_rag.evaluation.consistency.self_consistency import SelfConsistency
from energy_rag.evaluation.groundedness.nli import NLIGroundedness
from energy_rag.generation.generator import GeneratedAnswer


class FakeGen:
    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.i = 0

    def generate(self, q, chunks):  # type: ignore[no-untyped-def]
        a = self.answers[self.i % len(self.answers)]
        self.i += 1
        return GeneratedAnswer(a, "fake", 10, 5, False)


def _nli_matching(keyword: str) -> NLIGroundedness:
    class _FakeEmb:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, t: str) -> list[float]:
            return [1.0, 0.0]

    nli = NLIGroundedness(embedder=_FakeEmb())

    def fake(ref: str, sents: list[str]) -> list[float]:
        return [0.9 if keyword in ref and keyword in s else 0.1 for s in sents]

    nli.support_scores = fake  # type: ignore[method-assign]
    return nli


def test_consistent_answers_score_high() -> None:
    sc = SelfConsistency(
        FakeGen(["reactive power required.", "reactive power needed."]),
        nli=_nli_matching("reactive"),
        n_samples=2,
    )
    r = sc.check("q", [], main_answer="reactive power is required.")
    assert r.consistency == 1.0


def test_drifting_answers_score_low() -> None:
    sc = SelfConsistency(
        FakeGen(["sky is blue.", "bananas yellow."]),
        nli=_nli_matching("reactive"),
        n_samples=2,
    )
    r = sc.check("q", [], main_answer="reactive power is required.")
    assert r.consistency == 0.0


def test_n_samples_recorded() -> None:
    sc = SelfConsistency(
        FakeGen(["a.", "b.", "c."]),
        nli=_nli_matching("x"),
        n_samples=3,
    )
    r = sc.check("q", [], main_answer="ref.")
    assert r.n_samples == 3
    assert len(r.sample_answers) == 3
