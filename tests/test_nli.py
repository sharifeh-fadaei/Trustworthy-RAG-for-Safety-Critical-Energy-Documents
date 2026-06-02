"""Tests for the embedding-based groundedness route. Embedder faked — no API."""

from energy_rag.evaluation.groundedness.nli import (
    NLIGroundedness,
    split_context_units,
    split_sentences,
)


class FakeEmbedder:
    """Maps keywords to fixed vectors so similarity is controllable."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            low = t.lower()
            if "reactive" in low:
                out.append([1.0, 0.0])
            elif "paris" in low:
                out.append([0.0, 1.0])
            else:
                out.append([0.7, 0.7])
        return out

    def embed_query(self, t: str) -> list[float]:
        return self.embed_texts([t])[0]


def test_split_sentences() -> None:
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]


def test_split_context_units_nonempty() -> None:
    assert split_context_units("line one\n\nline two") == ["line one", "line two"]


def test_supported_and_unsupported() -> None:
    nli = NLIGroundedness(embedder=FakeEmbedder(), threshold=0.5)
    res = nli.check(
        answer="Reactive power is required. Paris is the capital.",
        context="Generators provide reactive power.",
    )
    assert res.score == 0.5
    assert res.claims[0].supported is True
    assert res.claims[1].supported is False


def test_threshold_respected() -> None:
    # "other" maps to [0.7,0.7]; vs reactive context [1,0] cosine ~0.707
    nli = NLIGroundedness(embedder=FakeEmbedder(), threshold=0.8)
    res = nli.check(answer="other text here.", context="reactive power.")
    assert res.claims[0].supported is False  # 0.707 < 0.8


def test_empty_answer_scores_one() -> None:
    nli = NLIGroundedness(embedder=FakeEmbedder())
    res = nli.check("", "ctx")
    assert res.score == 1.0
    assert res.claims == []


def test_no_api_tokens_reported() -> None:
    nli = NLIGroundedness(embedder=FakeEmbedder())
    res = nli.check("reactive power.", "reactive power.")
    assert res.prompt_tokens == 0
    assert res.completion_tokens == 0
