"""Question generation for the evaluation set — Phase 3.

Generates evaluation questions directly from document chunks using an LLM. The
point of doing this with several independent models (Claude, GPT-4, Gemini) is
to avoid the bias of any single source: each model has different tendencies, so
the union of their questions is more diverse than any one model's, and questions
that several models independently produce form a high-confidence core.

Provider-agnostic by design: "use three models" is just three model names
through the same OpenRouter interface.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Question types we ask generators to produce, matching the evaluation design.
QUESTION_TYPES = ("single_fact", "numerical", "multi_hop", "definition")

GEN_SYSTEM_PROMPT = (
    "You generate evaluation questions for a document-retrieval system, from a "
    "passage of an energy regulatory document. Write questions that can be "
    "answered using only the passage. Vary the difficulty. For each question give "
    "its type, one of: single_fact, numerical, multi_hop, definition. "
    "Return ONLY valid JSON, no markdown, in this shape:\n"
    '{"questions": [{"question": "<text>", "type": "<type>"}]}'
)


@dataclass
class GeneratedQuestion:
    """One evaluation question with its provenance.

    Tracking where each question came from is the whole point: results can later
    be broken down by channel and by generating model.

    Attributes:
        question: The question text.
        question_type: One of QUESTION_TYPES (best-effort; from the generator).
        source_model: The model that produced it (e.g. "openai/gpt-4o").
        source_channel: Which generation channel (e.g. "multi_llm").
        source_chunk_index: Index of the chunk it was generated from, if any.
    """

    question: str
    question_type: str
    source_model: str
    source_channel: str
    source_chunk_index: int | None


def _parse_questions_json(raw: str) -> list[tuple[str, str]]:
    """Parse a generator JSON reply into (question, type) pairs.

    Tolerates markdown-fenced JSON. Raises ValueError on unparseable output.
    """
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        if "```" in cleaned:
            cleaned = cleaned[: cleaned.index("```")]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        items = data["questions"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"Could not parse generator output as expected JSON: {exc}") from exc

    pairs: list[tuple[str, str]] = []
    for item in items:
        q = str(item["question"]).strip()
        t = str(item.get("type", "single_fact")).strip()
        if t not in QUESTION_TYPES:
            t = "single_fact"
        if q:
            pairs.append((q, t))
    return pairs


class QuestionGenerator(Protocol):
    """Interface every question generator must satisfy."""

    def generate(self, chunk_text: str, chunk_index: int, n: int) -> list[GeneratedQuestion]:
        """Generate up to n questions from one chunk."""
        ...


class OpenRouterQuestionGenerator:
    """Generates questions from chunks via an OpenRouter chat model.

    Args:
        model: Model name in "provider/model" form. This is also recorded as the
            source_model on every question it produces.
        api_key: OpenRouter API key. If None, read from OPENROUTER_API_KEY.
        channel: The generation channel label stamped on each question.

    Raises:
        ValueError: If no API key is available.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        channel: str = "multi_llm",
    ) -> None:
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "No OpenRouter API key. Set OPENROUTER_API_KEY in your .env or pass api_key=..."
            )
        self.model = model
        self.channel = channel
        self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key)

    def generate(self, chunk_text: str, chunk_index: int, n: int = 3) -> list[GeneratedQuestion]:
        """Generate up to n questions from one chunk."""
        if not chunk_text.strip():
            return []

        user_message = f"Generate {n} questions from this passage.\n\nPASSAGE:\n{chunk_text}"
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0.7,  # some variety in the questions
            messages=[
                {"role": "system", "content": GEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        raw = response.choices[0].message.content or ""
        pairs = _parse_questions_json(raw)

        return [
            GeneratedQuestion(
                question=q,
                question_type=t,
                source_model=self.model,
                source_channel=self.channel,
                source_chunk_index=chunk_index,
            )
            for q, t in pairs
        ]
