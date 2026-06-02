"""Chunking — step 2 of the ingestion pipeline.

Splits a parsed document's Markdown into smaller passages ("chunks") so each
can be embedded and retrieved on its own. A whole document is too large to
embed as a single vector; small chunks let retrieval return only the passages
relevant to a question.

Chunk size and overlap are deliberately parameters, not fixed values, because
the spec treats them as experimental variables to be tuned later (Phase 5).
Chunks are measured in tokens, not characters, because tokens are what the
embedding and generation models actually cost and consume.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken


@dataclass
class Chunk:
    """One passage of a document, ready to be embedded.

    Attributes:
        text: The chunk's text content.
        index: Position of this chunk within the document (0-based).
        token_count: Number of tokens in this chunk.
        source_path: Where the original document came from (for citations).
    """

    text: str
    index: int
    token_count: int
    source_path: str


def chunk_text(
    text: str,
    source_path: str,
    chunk_size: int = 512,
    overlap: int = 64,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    """Split text into token-bounded chunks with overlap.

    Overlap means consecutive chunks share some tokens at their boundary. This
    avoids cutting a sentence or a fact exactly in half and losing it from both
    chunks — the shared tokens keep boundary context retrievable.

    Args:
        text: The document text to split (typically Markdown from the parser).
        source_path: Origin of the document, carried onto each chunk for citation.
        chunk_size: Target tokens per chunk.
        overlap: Tokens shared between consecutive chunks. Must be < chunk_size.
        encoding_name: Tokenizer used to measure chunk boundaries.

    Returns:
        A list of Chunk objects in document order.

    Raises:
        ValueError: If chunk_size <= 0, overlap < 0, or overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    encoding = tiktoken.get_encoding(encoding_name)
    tokens = encoding.encode(text)

    if not tokens:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        chunk_str = encoding.decode(window)
        chunks.append(
            Chunk(
                text=chunk_str,
                index=len(chunks),
                token_count=len(window),
                source_path=source_path,
            )
        )
        # Stop once this window reached the end, so we don't emit a tiny
        # trailing chunk made only of overlap tokens.
        if start + chunk_size >= len(tokens):
            break

    return chunks
