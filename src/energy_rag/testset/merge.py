"""Merging and deduplicating generated questions.

Questions arrive from several models (and later, several channels). This module
combines them into one bank, removing near-duplicates. Crucially, when more than
one model produces the same question, that agreement is recorded rather than
thrown away — questions multiple models independently ask form the
high-confidence core of the evaluation set.

This module uses normalized-text matching for deduplication (fast, no API). A
semantic-similarity pass for near-duplicates that are worded differently is a
planned addition; normalized text catches exact and trivially-reworded repeats.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from energy_rag.testset.question_gen import GeneratedQuestion


@dataclass
class MergedQuestion:
    """A deduplicated question with the provenance of every source that produced it.

    Attributes:
        question: The question text (first-seen form).
        question_type: The question's type.
        source_models: Every model that produced this question.
        source_channels: Every channel this question came through.
        source_chunk_index: Chunk it was generated from, if any.
        agreement: How many distinct models produced it. >1 means high-confidence.
    """

    question: str
    question_type: str
    source_models: set[str] = field(default_factory=set)
    source_channels: set[str] = field(default_factory=set)
    source_chunk_index: int | None = None

    @property
    def agreement(self) -> int:
        """Number of distinct models that independently produced this question."""
        return len(self.source_models)


def normalize(question: str) -> str:
    """Normalize a question for duplicate matching.

    Lowercases, strips punctuation, and collapses whitespace so that trivial
    wording differences ("...generators?" vs "... generators.") match.
    """
    text = question.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def merge_questions(questions: list[GeneratedQuestion]) -> list[MergedQuestion]:
    """Merge questions, deduplicating by normalized text and tracking agreement.

    Returns merged questions sorted by agreement (highest first), so the
    high-confidence core — questions multiple models produced — sits at the top.
    """
    by_key: dict[str, MergedQuestion] = {}

    for q in questions:
        key = normalize(q.question)
        if not key:
            continue
        if key not in by_key:
            by_key[key] = MergedQuestion(
                question=q.question,
                question_type=q.question_type,
                source_chunk_index=q.source_chunk_index,
            )
        merged = by_key[key]
        merged.source_models.add(q.source_model)
        merged.source_channels.add(q.source_channel)

    return sorted(by_key.values(), key=lambda m: m.agreement, reverse=True)
