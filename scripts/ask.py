"""Ask a question against the already-indexed corpus, optionally by category.

Index first with: uv run python scripts/index_corpus.py

Usage:
    # search all documents
    uv run python scripts/ask.py "What are reactive power requirements?"

    # restrict to one or more categories
    uv run python scripts/ask.py "What are reactive power requirements?" regulation
    uv run python scripts/ask.py "What did the reports find?" monitoring_report adequacy_report
"""

import sys

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.generation.generator import OpenRouterGenerator
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import ChromaVectorStore


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python scripts/ask.py "<question>" [category ...]')
        raise SystemExit(1)

    question = sys.argv[1]
    categories = sys.argv[2:] or None
    load_dotenv()

    store = ChromaVectorStore(persist_dir="chroma")
    if store.count() == 0:
        print("store is empty — run: uv run python scripts/index_corpus.py")
        raise SystemExit(1)

    pipe = RagPipeline(
        embedder=OpenRouterEmbedder(),
        store=store,
        generator=OpenRouterGenerator(),
    )
    result = pipe.answer(question, top_k=5, categories=categories)

    scope = ", ".join(categories) if categories else "all documents"
    print(f"Q: {result.question}")
    print(f"(scope: {scope})\n")
    print(f"A: {result.generated.answer}\n")
    print("sources cited map to:")
    for i, c in enumerate(result.chunks, start=1):
        cat = f"[{c.category}] " if c.category else ""
        print(f"  [{i}] {cat}{c.citation()}  (distance {c.distance:.3f})")
    g = result.generated
    print(
        f"\nmodel: {g.model} | tokens in/out: "
        f"{g.prompt_tokens}/{g.completion_tokens} | refused: {g.refused}"
    )


if __name__ == "__main__":
    main()
