"""Parse and chunk a single document, then report chunk statistics.

Usage:
    uv run python scripts/chunk_one.py data/raw/rfg_2016_631.pdf
"""

import sys

from energy_rag.ingestion.chunker import chunk_text
from energy_rag.ingestion.parser import parse_document


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python scripts/chunk_one.py <path-to-document>")
        raise SystemExit(1)

    parsed = parse_document(sys.argv[1])
    chunks = chunk_text(parsed.markdown, source_path=str(parsed.source_path))

    print(f"source       : {parsed.source_path}")
    print(f"total tokens : {parsed.token_count}")
    print(f"chunks       : {len(chunks)}")
    if chunks:
        sizes = [c.token_count for c in chunks]
        print(f"chunk tokens : min {min(sizes)}, max {max(sizes)}, avg {sum(sizes) // len(sizes)}")
        print("--- first chunk ---")
        print(chunks[0].text[:400])


if __name__ == "__main__":
    main()
