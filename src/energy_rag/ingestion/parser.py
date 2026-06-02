"""Document parsing — step 1 of the ingestion pipeline.

Converts a source document (PDF, DOCX, HTML, ...) into clean Markdown using
MarkItDown. Markdown preserves structure (headings, tables, lists) while
dropping layout noise, and is token-efficient — which matters because every
downstream token costs money at embedding and generation time.

Token counts are reported at parse time so cost is visible from the very first
stage of the pipeline rather than discovered later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tiktoken
from markitdown import MarkItDown


@dataclass
class ParsedDocument:
    """The result of parsing one source document.

    Attributes:
        source_path: Where the original file lives on disk.
        markdown: The document converted to Markdown text.
        token_count: Number of tokens in the Markdown, by the given encoding.
        encoding_name: Which tokenizer was used to count (for reproducibility).
    """

    source_path: Path
    markdown: str
    token_count: int
    encoding_name: str


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in a string.

    cl100k_base is the encoding used by OpenAI's text-embedding-3 and GPT-4
    family, so this is a realistic estimate of embedding/generation cost.

    If the tiktoken encoding cannot be loaded (e.g. no network on first use),
    falls back to a rough word-count estimate so parsing never hard-fails on
    token counting alone. The estimate uses ~1.3 tokens per word, a common
    English approximation.
    """
    try:
        encoding = tiktoken.get_encoding(encoding_name)
        return len(encoding.encode(text))
    except Exception:
        return int(len(text.split()) * 1.3)


def parse_document(path: str | Path, encoding_name: str = "cl100k_base") -> ParsedDocument:
    """Parse a document into Markdown and measure its token count.

    Args:
        path: Path to the source file (PDF, DOCX, HTML, etc.).
        encoding_name: Tokenizer to use for the token count.

    Returns:
        A ParsedDocument with the Markdown text and its token count.

    Raises:
        FileNotFoundError: If the path does not point to an existing file.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"No file at: {source_path}")

    converter = MarkItDown()
    result = converter.convert(str(source_path))
    markdown = result.text_content

    return ParsedDocument(
        source_path=source_path,
        markdown=markdown,
        token_count=count_tokens(markdown, encoding_name),
        encoding_name=encoding_name,
    )
