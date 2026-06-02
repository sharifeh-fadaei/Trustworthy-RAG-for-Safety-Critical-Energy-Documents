"""Evaluation runner — Phase 3 part 2, the first real evaluation run.

Takes a set of questions, runs each through the RAG pipeline to get an answer,
scores the answer's groundedness, and aggregates the results. This is what turns
the trust layer from a single-query check into a measurement over the whole
evaluation set.

Results are broken down by question type and by source channel, because where a
question came from is itself a signal about reliability (the point of the
multi-channel test-set design).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from energy_rag.evaluation.groundedness.llm_judge import GroundednessChecker
from energy_rag.generation.generator import build_context_block
from energy_rag.pipeline import RagPipeline


@dataclass
class EvalRecord:
    """The evaluation outcome for one question."""

    question: str
    question_type: str
    source_channel: str
    groundedness: float
    refused: bool
    n_claims: int
    n_supported: int


@dataclass
class EvalReport:
    """Aggregated results across all evaluated questions."""

    records: list[EvalRecord] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.records)

    @property
    def mean_groundedness(self) -> float:
        if not self.records:
            return 0.0
        return sum(r.groundedness for r in self.records) / len(self.records)

    @property
    def refusal_rate(self) -> float:
        if not self.records:
            return 0.0
        return sum(1 for r in self.records if r.refused) / len(self.records)

    def by_question_type(self) -> dict[str, float]:
        """Mean groundedness grouped by question type."""
        return self._mean_grouped(lambda r: r.question_type)

    def by_channel(self) -> dict[str, float]:
        """Mean groundedness grouped by source channel."""
        return self._mean_grouped(lambda r: r.source_channel)

    def _mean_grouped(self, key) -> dict[str, float]:  # type: ignore[no-untyped-def]
        buckets: dict[str, list[float]] = defaultdict(list)
        for r in self.records:
            buckets[key(r)].append(r.groundedness)
        return {k: sum(v) / len(v) for k, v in sorted(buckets.items())}


@dataclass
class _Question:
    """Minimal question shape the runner needs."""

    text: str
    question_type: str
    source_channel: str


def run_evaluation(
    questions: list[_Question],
    pipeline: RagPipeline,
    judge: GroundednessChecker,
    top_k: int = 5,
) -> EvalReport:
    """Run every question through RAG and score its groundedness.

    For each question: retrieve + generate (Q, C, A), then judge A against C.
    Returns an EvalReport with per-question records and aggregates.
    """
    report = EvalReport()

    for q in questions:
        result = pipeline.answer(q.text, top_k=top_k)
        context = build_context_block(result.chunks)
        grounding = judge.check(result.generated.answer, context)
        n_supported = sum(1 for c in grounding.claims if c.supported)

        report.records.append(
            EvalRecord(
                question=q.text,
                question_type=q.question_type,
                source_channel=q.source_channel,
                groundedness=grounding.score,
                refused=result.generated.refused,
                n_claims=len(grounding.claims),
                n_supported=n_supported,
            )
        )

    return report
