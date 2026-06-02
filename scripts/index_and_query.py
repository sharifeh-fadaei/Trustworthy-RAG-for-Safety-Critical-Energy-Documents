"""Index a full document into Chroma, then run a query against it.

Reads OPENROUTER_API_KEY from .env. Embeds the whole document (one-time cost,
fractions of a cent), stores it, then embeds your question and retrieves the
closest chunks.

Usage:
    uv run python scripts/index_and_query.py data/raw/rfg_2016_631.pdf "your question here"
"""

import sys

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.ingestion.chunker import chunk_text
from energy_rag.ingestion.parser import parse_document
from energy_rag.retrieval.vector_store import ChromaVectorStore


def main() -> None:
    if len(sys.argv) != 3:
        print('usage: python scripts/index_and_query.py <document> "<question>"')
        raise SystemExit(1)

    doc_path, question = sys.argv[1], sys.argv[2]
    load_dotenv()

    embedder = OpenRouterEmbedder()
    store = ChromaVectorStore(persist_dir="chroma")

    # Index only if empty, so re-runs don't re-embed.
    if store.count() == 0:
        parsed = parse_document(doc_path)
        chunks = chunk_text(parsed.markdown, source_path=str(parsed.source_path))
        print(f"embedding {len(chunks)} chunks (one-time)...")
        vectors = embedder.embed_texts([c.text for c in chunks])
        store.add(chunks, vectors)
        print(f"stored {store.count()} chunks.")
    else:
        print(f"using existing store with {store.count()} chunks.")

    q_vec = embedder.embed_query(question)
    results = store.query(q_vec, top_k=3)

    print(f"\nquestion: {question}\n")
    for i, r in enumerate(results, 1):
        print(f"--- result {i}  (distance {r.distance:.4f}, chunk #{r.chunk_index}) ---")
        print(r.text[:300].strip())
        print()


if __name__ == "__main__":
    main()
