"""Self-consistency check — the third trust signal (Phase 4).

The idea (from the SelfCheckGPT line of work): ask the same question several
times with some sampling randomness. If the model is confident and grounded,
the answers agree. If it is uncertain or hallucinating, they drift apart. High
disagreement is a hallucination signal that needs no reference answer.

Agreement between answers is measured with the local NLI model: each extra
answer is checked for entailment against the first ("main") answer. This reuses
the NLI route, so the only cost is the repeated generations themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

from energy_rag.evaluation.groundedness.nli import NLIGroundedness, split_sentences
from energy_rag.generation.generator import Generator
from energy_rag.retrieval.vector_store import RetrievedChunk


@dataclass
class ConsistencyResult:
    """The outcome of a self-consistency check.

    Attributes:
        consistency: Mean agreement of the sampled answers with the main answer,
            0.0-1.0. High = answers converge (confident); low = they drift.
        n_samples: How many extra answers were sampled and compared.
        main_answer: The first (reference) answer.
        sample_answers: The additional sampled answers.
    """

    consistency: float
    n_samples: int
    main_answer: str
    sample_answers: list[str]


class SelfConsistency:
    """Measures answer stability by resampling and checking agreement.

    Args:
        generator: The generator to resample from (should have temperature > 0
            so repeated answers can vary).
        nli: NLI route used to measure agreement between answers.
        n_samples: How many extra answers to draw for comparison.
    """

    def __init__(
        self,
        generator: Generator,
        nli: NLIGroundedness | None = None,
        n_samples: int = 3,
    ) -> None:
        self._generator = generator
        self._nli = nli or NLIGroundedness()
        self.n_samples = n_samples

    def _agreement(self, reference: str, candidate: str) -> float:
        """Agreement = fraction of candidate sentences entailed by the reference."""
        sentences = split_sentences(candidate)
        if not sentences:
            return 1.0
        scores = self._nli.support_scores(reference, sentences)
        supported = sum(1 for s in scores if s >= self._nli.threshold)
        return supported / len(sentences)

    def check(
        self, question: str, chunks: list[RetrievedChunk], main_answer: str
    ) -> ConsistencyResult:
        """Resample answers for the question and measure their agreement.

        Args:
            question: The question to resample.
            chunks: The retrieved context to answer from (same for every sample).
            main_answer: The original answer to compare the samples against.

        Returns:
            A ConsistencyResult; consistency near 1.0 means answers converge.
        """
        samples: list[str] = []
        for _ in range(self.n_samples):
            generated = self._generator.generate(question, chunks)
            samples.append(generated.answer)

        if not samples:
            return ConsistencyResult(1.0, 0, main_answer, [])

        agreements = [self._agreement(main_answer, s) for s in samples]
        consistency = sum(agreements) / len(agreements)
        return ConsistencyResult(
            consistency=consistency,
            n_samples=len(samples),
            main_answer=main_answer,
            sample_answers=samples,
        )
