"""Tests for the RAG pipeline wiring. All components faked — no API calls."""

from energy_rag.generation.generator import GeneratedAnswer
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import RetrievedChunk


class FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


class FakeStore:
    def add(self, chunks, vectors) -> None:  # type: ignore[no-untyped-def]
        pass

    def query(self, query_vector, top_k, categories=None):  # type: ignore[no-untyped-def]
        return [RetrievedChunk(text="ctx", source_path="d.md", chunk_index=0, distance=0.2)]


class FakeGenerator:
    def generate(self, question, chunks):  # type: ignore[no-untyped-def]
        return GeneratedAnswer(
            answer="answer [1]",
            model="fake",
            prompt_tokens=10,
            completion_tokens=2,
            refused=False,
        )


def test_answer_produces_qca_triple() -> None:
    pipe = RagPipeline(FakeEmbedder(), FakeStore(), FakeGenerator())
    result = pipe.answer("my question", top_k=1)
    assert result.question == "my question"
    assert len(result.chunks) == 1
    assert result.generated.answer == "answer [1]"
