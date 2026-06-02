"""Tests for the document parser (ingestion step 1)."""

from pathlib import Path

import pytest

from energy_rag.ingestion.parser import ParsedDocument, count_tokens, parse_document


def test_count_tokens_nonempty() -> None:
    assert count_tokens("hello world") > 0


def test_count_tokens_empty() -> None:
    assert count_tokens("") == 0


def test_parse_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        parse_document("does_not_exist.pdf")


def test_parse_returns_markdown(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("# Article 1\nType C modules shall comply.")
    result = parse_document(sample)
    assert isinstance(result, ParsedDocument)
    assert "Type C" in result.markdown
    assert result.token_count > 0
    assert result.source_path == sample
