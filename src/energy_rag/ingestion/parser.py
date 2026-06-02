"""Document parsing — step 1 of ingestion, now page-aware.

Converts a PDF into Markdown using pymupdf4llm. Unlike a flat conversion, this
keeps page boundaries: the result is a list of pages, each with its page number
and Markdown text. Page numbers flow downstream so a citation can say
"page 22" instead of just "chunk 48".

Markdown is still the output format (tables and headings survive, and it stays
token-efficient), so nothing is lost relative to the previous parser — page
tracking is gained on top.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf4llm
import tiktoken


@dataclass
class Page:
    """One page of a parsed document.

    Attributes:
        page_number: 1-based page number as it appears in the PDF.
        markdown: The page's content as Markdown.
    """

    page_number: int
    markdown: str


@dataclass
class ParsedDocument:
    """The result of parsing one document, page by page.

    Attributes:
        source_path: Where the original file lives on disk.
        pages: The document's pages in order.
        token_count: Tokens across the whole document (cost estimate).
        encoding_name: Tokenizer used for the count.
    """

    source_path: Path
    pages: list[Page]
    token_count: int
    encoding_name: str

    @property
    def markdown(self) -> str:
        """The whole document as one Markdown string (pages joined in order)."""
        return "\n\n".join(p.markdown for p in self.pages)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in a string, falling back to a word estimate if needed.

    cl100k_base matches OpenAI's embedding/GPT-4 family, so the count is a
    realistic cost estimate. If the encoding can't load (e.g. no network on
    first use), falls back to ~1.3 tokens per word so parsing never hard-fails.
    """
    try:
        encoding = tiktoken.get_encoding(encoding_name)
        return len(encoding.encode(text))
    except Exception:
        return int(len(text.split()) * 1.3)


def parse_document(path: str | Path, encoding_name: str = "cl100k_base") -> ParsedDocument:
    """Parse a document into per-page Markdown and measure its token count.

    Args:
        path: Path to the source PDF.
        encoding_name: Tokenizer to use for the token count.

    Returns:
        A ParsedDocument with one Page per PDF page.

    Raises:
        FileNotFoundError: If the path does not point to an existing file.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"No file at: {source_path}")

    page_dicts = pymupdf4llm.to_markdown(str(source_path), page_chunks=True, show_progress=False)

    pages = [
        Page(page_number=int(pd["metadata"]["page_number"]), markdown=str(pd["text"]))
        for pd in page_dicts
    ]

    full_text = "\n\n".join(p.markdown for p in pages)
    return ParsedDocument(
        source_path=source_path,
        pages=pages,
        token_count=count_tokens(full_text, encoding_name),
        encoding_name=encoding_name,
    )
