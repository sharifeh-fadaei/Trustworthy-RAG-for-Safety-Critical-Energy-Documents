"""Chunking — step 2 of ingestion, now page- and article-aware.

Splits a parsed document into token-sized chunks. Chunking is done page by page
so every chunk knows exactly which page it came from, and article/section
headers ("Article 13") are detected and carried onto each chunk. This is what
lets a citation say "Article 13, page 22" instead of "chunk 48".

Chunk size and overlap stay configurable (tuned later). Chunks are measured in
tokens because tokens are what embedding and generation actually cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import tiktoken

from energy_rag.ingestion.parser import ParsedDocument

# Matches "Article 13", "Article 13a", "Article 13 —", etc. Regulatory texts use
# this; reports without articles simply yield no match and rely on page numbers.
_ARTICLE_RE = re.compile(r"\bArticle\s+(\d+[a-z]?)\b", re.IGNORECASE)


@dataclass
class Chunk:
    """One passage of a document, ready to be embedded.

    Attributes:
        text: The chunk's text content.
        index: Position of this chunk within the document (0-based).
        token_count: Number of tokens in this chunk.
        source_path: Origin document (for citations).
        page_number: PDF page this chunk came from, if known.
        article: Article/section the chunk falls under, if detected.
        category: Document category (e.g. 'regulation', 'monitoring_report').
        doc_date: Document date as a string (e.g. '2016' or '2016-04-14').
    """

    text: str
    index: int
    token_count: int
    source_path: str
    page_number: int | None = None
    article: str | None = None
    category: str | None = None
    doc_date: str | None = None


def _chunk_one_text(
    tokens: list[int],
    encoding: tiktoken.Encoding,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int]]:
    """Window a single page's tokens into (text, token_count) pieces."""
    pieces: list[tuple[str, int]] = []
    step = chunk_size - overlap
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        pieces.append((encoding.decode(window), len(window)))
        if start + chunk_size >= len(tokens):
            break
    return pieces


def chunk_document(
    parsed: ParsedDocument,
    chunk_size: int = 512,
    overlap: int = 64,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    """Chunk a parsed document page by page, tagging page number and article.

    Args:
        parsed: The page-aware parsed document.
        chunk_size: Target tokens per chunk.
        overlap: Tokens shared between consecutive chunks (must be < chunk_size).
        encoding_name: Tokenizer used to measure chunk boundaries.

    Returns:
        Chunks in document order, each tagged with its page and (if found) article.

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
    chunks: list[Chunk] = []
    current_article: str | None = None

    for page in parsed.pages:
        # Track the latest article header seen up to and within this page.
        found = _ARTICLE_RE.findall(page.markdown)
        page_tokens = encoding.encode(page.markdown)
        if not page_tokens:
            if found:
                current_article = found[-1]
            continue

        for text, count in _chunk_one_text(page_tokens, encoding, chunk_size, overlap):
            # If this chunk's text introduces an article header, adopt it.
            in_chunk = _ARTICLE_RE.findall(text)
            if in_chunk:
                current_article = in_chunk[0]
            chunks.append(
                Chunk(
                    text=text,
                    index=len(chunks),
                    token_count=count,
                    source_path=str(parsed.source_path),
                    page_number=page.page_number,
                    article=current_article,
                )
            )
        if found:
            current_article = found[-1]

    return chunks


def chunk_text(
    text: str,
    source_path: str,
    chunk_size: int = 512,
    overlap: int = 64,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    """Chunk a plain string (no page info). Kept for simple cases and tests.

    Produces chunks with page_number=None. Prefer chunk_document for real
    documents so page numbers are preserved.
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
    for piece_text, count in _chunk_one_text(tokens, encoding, chunk_size, overlap):
        article = None
        found = _ARTICLE_RE.findall(piece_text)
        if found:
            article = found[0]
        chunks.append(
            Chunk(
                text=piece_text,
                index=len(chunks),
                token_count=count,
                source_path=source_path,
                page_number=None,
                article=article,
            )
        )
    return chunks
