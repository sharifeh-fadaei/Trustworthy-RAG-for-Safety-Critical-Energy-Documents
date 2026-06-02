"""Index the document corpus, each document tagged with category and date.

Edit the CORPUS list below to match your files. Run this once; afterwards ask.py
queries the stored index without re-embedding (already-indexed docs are skipped).

Categories let retrieval be scoped later (e.g. answer only from regulations).

Usage:
    uv run python scripts/index_corpus.py
"""

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.generation.generator import OpenRouterGenerator
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import ChromaVectorStore

# (path, category, date). Edit to match your corpus.
CORPUS = [
    ("data/raw/rfg_2016_631.pdf", "regulation", "2016"),
    ("data/raw/OJ_L_202401711_EN_TXT.pdf", "regulation", "2024"),
    ("data/raw/MonitoringReport2025.pdf", "monitoring_report", "2025"),
    ("data/raw/RFR-2025-Main-report-combined.pdf", "adequacy_report", "2025"),
]


def main() -> None:
    load_dotenv()
    store = ChromaVectorStore(persist_dir="chroma")
    pipe = RagPipeline(
        embedder=OpenRouterEmbedder(),
        store=store,
        generator=OpenRouterGenerator(),
    )

    for path, category, date in CORPUS:
        n = pipe.index_document(path, category=category, doc_date=date)
        if n:
            print(f"indexed {n:>4} chunks  [{category}, {date}]  {path}")
        else:
            print(f"skipped (already indexed)  {path}")

    print(f"\nstore now holds {store.count()} chunks across {len(CORPUS)} documents.")


if __name__ == "__main__":
    main()
