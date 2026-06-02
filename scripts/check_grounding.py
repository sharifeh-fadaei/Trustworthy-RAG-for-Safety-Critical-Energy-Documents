"""Run the full RAG pipeline on a question, then score the answer's groundedness.

Shows the trust layer in action: the answer plus a per-claim breakdown of what
is and isn't supported by the retrieved context.

IMPORTANT — the judge model is deliberately a DIFFERENT model family from the
generator. If the same model both writes and grades the answer, shared blind
spots make the score look better than it is (the "circular evaluation" problem).
Using an independent judge is the first defense against that. Both are plain
settings here, so you can change either freely.

Usage:
    uv run python scripts/check_grounding.py data/raw/rfg_2016_631.pdf "your question"
"""

import sys

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.evaluation.groundedness.llm_judge import LLMJudgeGroundedness
from energy_rag.generation.generator import OpenRouterGenerator, build_context_block
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import ChromaVectorStore

# The answer is written by one model family and judged by another, on purpose.
GENERATOR_MODEL = "openai/gpt-4o-mini"
JUDGE_MODEL = "anthropic/claude-3.5-sonnet"


def main() -> None:
    if len(sys.argv) != 3:
        print('usage: python scripts/check_grounding.py <document> "<question>"')
        raise SystemExit(1)

    doc_path, question = sys.argv[1], sys.argv[2]
    load_dotenv()

    store = ChromaVectorStore(persist_dir="chroma")
    pipe = RagPipeline(
        embedder=OpenRouterEmbedder(),
        store=store,
        generator=OpenRouterGenerator(model=GENERATOR_MODEL),
    )
    if store.count() == 0:
        pipe.index_document(doc_path)

    result = pipe.answer(question, top_k=5)
    context = build_context_block(result.chunks)

    judge = LLMJudgeGroundedness(model=JUDGE_MODEL)
    grounding = judge.check(result.generated.answer, context)

    print(f"Q: {question}\n")
    print(f"A: {result.generated.answer}\n")
    print(f"generator: {GENERATOR_MODEL}")
    print(f"judge    : {JUDGE_MODEL}  (independent model family)\n")
    print(f"GROUNDEDNESS SCORE: {grounding.score:.2f}  ({len(grounding.claims)} claims)\n")
    for cv in grounding.claims:
        mark = "OK " if cv.supported else "XX "
        print(f"  [{mark}] {cv.claim}")
        if not cv.supported:
            print(f"         reason: {cv.reason}")
    print(f"\njudge cost: {grounding.prompt_tokens}/{grounding.completion_tokens} tokens")


if __name__ == "__main__":
    main()
