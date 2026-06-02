"""Compare the two groundedness routes on the same RAG answer.

Runs a question through RAG, then scores the answer with BOTH the LLM-judge
(API) and the NLI (local) route. Shows whether they agree — agreement is
evidence the trust signal is real; disagreement flags a hard case.

Usage:
    uv run python scripts/compare_groundedness.py "your question" [category ...]
"""

import sys

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.evaluation.groundedness.llm_judge import LLMJudgeGroundedness
from energy_rag.evaluation.groundedness.nli import NLIGroundedness
from energy_rag.generation.generator import OpenRouterGenerator, build_context_block
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import ChromaVectorStore

JUDGE_MODEL = "google/gemini-2.5-flash"


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python scripts/compare_groundedness.py "<question>" [category ...]')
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
    context = build_context_block(result.chunks)

    print(f"Q: {question}\n")
    print(f"A: {result.generated.answer}\n")

    judge = LLMJudgeGroundedness(model=JUDGE_MODEL)
    nli = NLIGroundedness()

    judge_res = judge.check(result.generated.answer, context)
    nli_res = nli.check(result.generated.answer, context)

    print("=== GROUNDEDNESS COMPARISON ===")
    print(
        f"LLM-judge ({JUDGE_MODEL}): {judge_res.score:.2f}  "
        f"({judge_res.prompt_tokens}/{judge_res.completion_tokens} tokens)"
    )
    print(f"NLI (local, free)        : {nli_res.score:.2f}  (0 tokens)")
    print(f"agreement gap            : {abs(judge_res.score - nli_res.score):.2f}\n")

    print("NLI per-sentence:")
    for c in nli_res.claims:
        mark = "OK " if c.supported else "XX "
        print(f"  [{mark}] ({c.reason}) {c.claim[:80]}")


if __name__ == "__main__":
    main()
