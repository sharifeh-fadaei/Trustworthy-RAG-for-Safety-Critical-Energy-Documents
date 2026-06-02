"""Embedding — step 3 of the ingestion pipeline.

Turns chunks (and, at query time, questions) into vectors so they can be compared
by meaning. The design is provider-agnostic: callers depend on the `Embedder`
interface, not on any one provider. Swapping OpenRouter for a local model later
means adding one new class, not changing the rest of the system.

The default implementation talks to OpenRouter's OpenAI-compatible embeddings
endpoint, so the same code works for OpenAI, Qwen, Gemini, and others just by
changing the model name.
"""

from __future__ import annotations

import os
from typing import Protocol

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"


class Embedder(Protocol):
    """Interface every embedder must satisfy.

    Anything with these two methods can be used as an embedder, so the rest of
    the system never needs to know which provider is behind it.
    """

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts (e.g. all chunks of a document) into vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into one vector."""
        ...


class OpenRouterEmbedder:
    """Embedder backed by OpenRouter's OpenAI-compatible embeddings endpoint.

    Args:
        model: The embedding model name, in OpenRouter's "provider/model" form.
        api_key: OpenRouter API key. If None, read from OPENROUTER_API_KEY.

    Raises:
        ValueError: If no API key is provided or found in the environment.
    """

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "No OpenRouter API key. Set OPENROUTER_API_KEY in your .env or pass api_key=..."
            )
        self.model = model
        self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in one API call.

        Returns one vector per input text, in the same order as the input.
        """
        if not texts:
            return []
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single string and return its vector."""
        return self.embed_texts([text])[0]
