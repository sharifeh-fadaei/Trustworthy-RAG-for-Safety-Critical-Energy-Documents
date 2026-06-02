"""Full RAG end to end: index a document (once) and answer a question.

Reads OPENROUTER_API_KEY from .env. On first run it indexes the document; later
runs reuse the stored vectors. Prints the answer with citations, the sources
each citation maps to, and the token cost.

Usage:
    uv run python scripts/ask.py data/raw/rfg_2016_631.pdf "your question"
"""

import sys

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.generation.generator import OpenRouterGenerator
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import ChromaVectorStore


def main() -> None:
    if len(sys.argv) != 3:
        print('usage: python scripts/ask.py <document> "<question>"')
        raise SystemExit(1)

    doc_path, question = sys.argv[1], sys.argv[2]
    load_dotenv()

    store = ChromaVectorStore(persist_dir="chroma")
    pipe = RagPipeline(
        embedder=OpenRouterEmbedder(),
        store=store,
        generator=OpenRouterGenerator(),
    )

    if store.count() == 0:
        n = pipe.index_document(doc_path)
        print(f"indexed {n} chunks (one-time).\n")
    else:
        print(f"using existing store ({store.count()} chunks).\n")

    result = pipe.answer(question, top_k=5)

    print(f"Q: {result.question}\n")
    print(f"A: {result.generated.answer}\n")
    print("sources cited map to:")
    for i, c in enumerate(result.chunks, start=1):
        print(f"  [{i}] {c.source_path} chunk #{c.chunk_index} (distance {c.distance:.3f})")
    g = result.generated
    print(
        f"\nmodel: {g.model} | tokens in/out: "
        f"{g.prompt_tokens}/{g.completion_tokens} | refused: {g.refused}"
    )


if __name__ == "__main__":
    main()
