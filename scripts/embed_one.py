"""Embed the first few chunks of a document to confirm the embedder works.

Reads OPENROUTER_API_KEY from the environment (.env). Embeds only the first 3
chunks so the test costs essentially nothing.

Usage:
    uv run python scripts/embed_one.py data/raw/rfg_2016_631.pdf
"""

import sys

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.ingestion.chunker import chunk_text
from energy_rag.ingestion.parser import parse_document


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python scripts/embed_one.py <path-to-document>")
        raise SystemExit(1)

    load_dotenv()  # loads OPENROUTER_API_KEY from .env

    parsed = parse_document(sys.argv[1])
    chunks = chunk_text(parsed.markdown, source_path=str(parsed.source_path))
    sample = chunks[:3]

    embedder = OpenRouterEmbedder()
    vectors = embedder.embed_texts([c.text for c in sample])

    print(f"model        : {embedder.model}")
    print(f"chunks tried : {len(sample)} (of {len(chunks)} total)")
    print(f"vectors back : {len(vectors)}")
    print(f"vector dims  : {len(vectors[0])}")
    print(f"first 5 nums : {vectors[0][:5]}")


if __name__ == "__main__":
    main()
