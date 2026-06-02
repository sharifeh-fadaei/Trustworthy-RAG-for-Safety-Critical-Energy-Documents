"""First full evaluation run: generate questions, answer them, score groundedness.

Pipeline: generate questions from the document with multiple models -> merge ->
run each through RAG -> judge groundedness with an INDEPENDENT model -> report
and save results.

Usage:
    uv run python scripts/run_evaluation.py data/raw/rfg_2016_631.pdf
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from energy_rag.embeddings.embedder import OpenRouterEmbedder
from energy_rag.evaluation.groundedness.llm_judge import LLMJudgeGroundedness
from energy_rag.evaluation.runner import _Question, run_evaluation
from energy_rag.generation.generator import OpenRouterGenerator
from energy_rag.ingestion.chunker import chunk_text
from energy_rag.ingestion.parser import parse_document
from energy_rag.pipeline import RagPipeline
from energy_rag.retrieval.vector_store import ChromaVectorStore
from energy_rag.testset.merge import merge_questions
from energy_rag.testset.question_gen import GeneratedQuestion, OpenRouterQuestionGenerator

# Independent models: answers and judging come from different families.
GENERATOR_MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku"]
ANSWER_MODEL = "openai/gpt-4o-mini"
JUDGE_MODEL = "google/gemini-2.5-flash"

CHUNKS_FOR_QUESTIONS = 3
QUESTIONS_PER_CHUNK = 2


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python scripts/run_evaluation.py <document>")
        raise SystemExit(1)

    doc_path = sys.argv[1]
    load_dotenv()

    # 1. Index the document.
    store = ChromaVectorStore(persist_dir="chroma")
    embedder = OpenRouterEmbedder()
    pipeline = RagPipeline(embedder, store, OpenRouterGenerator(model=ANSWER_MODEL))
    if store.count() == 0:
        n = pipeline.index_document(doc_path)
        print(f"indexed {n} chunks.")

    # 2. Generate questions from several models.
    parsed = parse_document(doc_path)
    chunks = chunk_text(parsed.markdown, source_path=str(parsed.source_path))[:CHUNKS_FOR_QUESTIONS]
    generated: list[GeneratedQuestion] = []
    for model in GENERATOR_MODELS:
        gen = OpenRouterQuestionGenerator(model=model)
        for chunk in chunks:
            try:
                generated.extend(gen.generate(chunk.text, chunk.index, n=QUESTIONS_PER_CHUNK))
            except Exception as exc:  # noqa: BLE001
                print(f"  generation failed ({model}, chunk {chunk.index}): {exc}")
    merged = merge_questions(generated)
    print(f"generated {len(generated)} -> {len(merged)} unique questions.\n")

    # 3. Evaluate: answer each, judge groundedness with an independent model.
    questions = [_Question(m.question, m.question_type, "multi_llm") for m in merged]
    judge = LLMJudgeGroundedness(model=JUDGE_MODEL)
    report = run_evaluation(questions, pipeline, judge)

    # 4. Report.
    print(f"=== EVALUATION ({report.n} questions) ===")
    print(f"answer model : {ANSWER_MODEL}")
    print(f"judge model  : {JUDGE_MODEL}  (independent)\n")
    print(f"mean groundedness : {report.mean_groundedness:.3f}")
    print(f"refusal rate      : {report.refusal_rate:.3f}\n")
    print("by question type:")
    for t, score in report.by_question_type().items():
        print(f"  {t:14s} {score:.3f}")

    # 5. Save.
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "phase3_first_run.json"
    out_path.write_text(
        json.dumps(
            {
                "answer_model": ANSWER_MODEL,
                "judge_model": JUDGE_MODEL,
                "mean_groundedness": report.mean_groundedness,
                "refusal_rate": report.refusal_rate,
                "by_question_type": report.by_question_type(),
                "records": [asdict(r) for r in report.records],
            },
            indent=2,
        )
    )
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
