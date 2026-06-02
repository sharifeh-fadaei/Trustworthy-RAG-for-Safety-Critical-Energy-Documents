"""Parse a single document and print its Markdown and token count.

Usage:
    PYTHONPATH=src python scripts/parse_one.py data/raw/rfg_2016_631.pdf
"""

import sys

from energy_rag.ingestion.parser import parse_document


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python scripts/parse_one.py <path-to-document>")
        raise SystemExit(1)

    result = parse_document(sys.argv[1])
    print(f"source : {result.source_path}")
    print(f"tokens : {result.token_count} ({result.encoding_name})")
    print(f"chars  : {len(result.markdown)}")
    print("--- first 1000 chars of markdown ---")
    print(result.markdown[:1000])


if __name__ == "__main__":
    main()
