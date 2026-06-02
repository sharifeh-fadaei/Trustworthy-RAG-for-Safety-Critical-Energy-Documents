"""Generation — step 5 of the pipeline, the last piece of the answering layer.

Takes a question plus the chunks retrieved for it, and asks an LLM to write an
answer grounded only in those chunks, with citations pointing back to them. If
the chunks don't contain the answer, the model is instructed to refuse rather
than guess — a clean refusal is more useful than a confident hallucination.

Provider-agnostic by design: callers depend on the `Generator` interface, and
the OpenRouter implementation works across providers by changing the model name.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from energy_rag.retrieval.vector_store import RetrievedChunk

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_GENERATION_MODEL = "openai/gpt-4o-mini"

REFUSAL_TEXT = "I don't have a document that covers this."

SYSTEM_PROMPT = (
    "You answer questions about energy and grid regulatory documents. "
    "Use ONLY the numbered context passages provided. "
    "Cite the passages you use with their number in square brackets, e.g. [1]. "
    "If the context does not contain the answer, reply with exactly: "
    f'"{REFUSAL_TEXT}" '
    "Do not use outside knowledge. Do not guess."
)


@dataclass
class GeneratedAnswer:
    """An answer produced by the generator.

    Attributes:
        answer: The answer text, with inline [n] citations.
        model: Which model produced it.
        prompt_tokens: Tokens sent (input cost).
        completion_tokens: Tokens generated (output cost).
        refused: True if the model returned the refusal text.
    """

    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    refused: bool


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt.

    Numbering starts at 1 so the model's [n] citations map to a human-readable
    list the caller can resolve back to source chunks.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[{i}] (source: {chunk.source_path}, chunk {chunk.chunk_index})\n{chunk.text}"
        )
    return "\n\n".join(parts)


class Generator(Protocol):
    """Interface every generator must satisfy."""

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        """Answer a question using only the given retrieved chunks."""
        ...


class OpenRouterGenerator:
    """Generator backed by OpenRouter's OpenAI-compatible chat endpoint.

    Args:
        model: Model name in OpenRouter "provider/model" form.
        api_key: OpenRouter API key. If None, read from OPENROUTER_API_KEY.
        temperature: Sampling temperature. 0.0 for deterministic answers.

    Raises:
        ValueError: If no API key is provided or found in the environment.
    """

    def __init__(
        self,
        model: str = DEFAULT_GENERATION_MODEL,
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "No OpenRouter API key. Set OPENROUTER_API_KEY in your .env or pass api_key=..."
            )
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key)

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        """Generate an answer grounded in the retrieved chunks.

        If no chunks are supplied, refuses immediately without an API call.
        """
        if not chunks:
            return GeneratedAnswer(
                answer=REFUSAL_TEXT,
                model=self.model,
                prompt_tokens=0,
                completion_tokens=0,
                refused=True,
            )

        context = build_context_block(chunks)
        user_message = f"Context passages:\n\n{context}\n\nQuestion: {question}"

        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )

        answer_text = (response.choices[0].message.content or "").strip()
        usage = response.usage

        return GeneratedAnswer(
            answer=answer_text,
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            refused=answer_text == REFUSAL_TEXT,
        )
