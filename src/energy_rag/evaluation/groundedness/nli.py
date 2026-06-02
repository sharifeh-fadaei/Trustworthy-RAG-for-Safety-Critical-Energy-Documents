"""Groundedness via embedding similarity — the second, lightweight route.

This is the local-ish, reference-free counterpart to the LLM-judge route. Rather
than asking a large model to judge claims, it checks each answer sentence against
the retrieved context using embedding similarity: a sentence whose meaning is
well-covered by some part of the context is "supported".

This is an embedding-based entailment *proxy*, not a formal NLI model. It was
chosen over a heavy local transformer (torch + a 400MB model) because it reuses
the embeddings the system already has, adds no large dependency, and still gives
a cheap signal that works by a different mechanism than the LLM judge — which is
the point of having a second route to compare against.

Why a second route at all:
- LLM-judge (API): interpretable, explains which claim fails, costs tokens.
- Embedding route (this): fast, cheap, mechanically different — so agreement
  between the two is evidence the trust signal is real, and disagreement flags
  hard cases.

Both satisfy the same GroundednessChecker interface.
"""

from __future__ import annotations

import math
import re

from energy_rag.embeddings.embedder import Embedder, OpenRouterEmbedder
from energy_rag.evaluation.groundedness.llm_judge import ClaimVerdict, GroundednessResult

# Cosine similarity above which an answer sentence counts as "supported" by
# some context passage. Tunable; 0.5 is a reasonable starting point.
DEFAULT_THRESHOLD = 0.5


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences for sentence-level checking.

    Simple rule-based splitter (sentence-ending punctuation followed by space).
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def split_context_units(context: str) -> list[str]:
    """Split the context into comparable units (non-empty lines / sentences)."""
    units: list[str] = []
    for line in context.splitlines():
        line = line.strip()
        if not line:
            continue
        units.extend(split_sentences(line))
    return units or [context.strip()]


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class NLIGroundedness:
    """Groundedness via embedding similarity between answer sentences and context.

    For each answer sentence, the highest similarity to any context unit is its
    support score. A sentence is "supported" if that score clears the threshold.
    The groundedness score is the fraction of supported sentences.

    Args:
        embedder: The embedder to use. Defaults to OpenRouterEmbedder.
        threshold: Cosine similarity above which a sentence is supported.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        # Embedder is created lazily on first use, so constructing this object
        # never requires an API key (matters for tests and for CI).
        self._given_embedder = embedder
        self._embedder_cache: Embedder | None = embedder
        self.threshold = threshold
        # Label kept generic; this route is an embedding proxy, not a model name.
        self.model_name = "embedding-similarity"

    @property
    def _embedder(self) -> Embedder:
        if self._embedder_cache is None:
            self._embedder_cache = OpenRouterEmbedder()
        return self._embedder_cache

    def support_scores(self, reference: str, sentences: list[str]) -> list[float]:
        """Max embedding similarity of each sentence to any unit of the reference.

        Shared helper used by check() and by the self-consistency check, which
        measures how well resampled answers are supported by the main answer.
        """
        if not sentences:
            return []
        ref_units = split_context_units(reference)
        sent_vecs = self._embedder.embed_texts(sentences)
        ref_vecs = self._embedder.embed_texts(ref_units)
        return [max((_cosine(sv, rv) for rv in ref_vecs), default=0.0) for sv in sent_vecs]

    def check(self, answer: str, context: str) -> GroundednessResult:
        """Score how well each answer sentence is supported by the context.

        Empty answers score 1.0 with no claims (nothing unsupported).
        """
        sentences = split_sentences(answer)
        if not sentences:
            return GroundednessResult(
                score=1.0,
                claims=[],
                model=self.model_name,
                prompt_tokens=0,
                completion_tokens=0,
            )

        scores = self.support_scores(context, sentences)

        claims: list[ClaimVerdict] = []
        for sentence, best in zip(sentences, scores, strict=True):
            claims.append(
                ClaimVerdict(
                    claim=sentence,
                    supported=best >= self.threshold,
                    reason=f"max_similarity={best:.2f}",
                )
            )

        supported = sum(1 for c in claims if c.supported)
        return GroundednessResult(
            score=supported / len(claims),
            claims=claims,
            model=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
        )
