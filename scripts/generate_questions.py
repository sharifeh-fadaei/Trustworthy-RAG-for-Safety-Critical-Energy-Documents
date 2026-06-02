"""Generate evaluation questions from a document using several models, then merge.

Each model generates questions independently from the same chunks. Questions
several models produce are marked as high-confidence (agreement > 1).

Usage:
    uv run python scripts/generate_questions.py data/raw/rfg_2016_631.pdf
"""

import sys

from dotenv import load_dotenv

from energy_rag.ingestion.chunker import chunk_text
from energy_rag.ingestion.parser import parse_document
from energy_rag.testset.merge import merge_questions
from energy_rag.testset.question_gen import GeneratedQuestion, OpenRouterQuestionGenerator

# Models to generate from. Change freely — provider-agnostic via OpenRouter.
MODELS = [
    "openai/gpt-4o-mini",
    "anthropic/claude-3.5-haiku",
    "google/gemini-flash-latest",
]

# Keep the demo cheap: a few chunks, a few questions each.
CHUNKS_TO_USE = 3
QUESTIONS_PER_CHUNK = 2


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python scripts/generate_questions.py <document>")
        raise SystemExit(1)

    load_dotenv()
    parsed = parse_document(sys.argv[1])
    chunks = chunk_text(parsed.markdown, source_path=str(parsed.source_path))[:CHUNKS_TO_USE]

    all_questions: list[GeneratedQuestion] = []
    for model in MODELS:
        gen = OpenRouterQuestionGenerator(model=model)
        for chunk in chunks:
            try:
                qs = gen.generate(chunk.text, chunk.index, n=QUESTIONS_PER_CHUNK)
                all_questions.extend(qs)
                print(f"  {model} / chunk {chunk.index}: {len(qs)} questions")
            except Exception as exc:  # noqa: BLE001 - report and continue per model
                print(f"  {model} / chunk {chunk.index}: FAILED ({exc})")

    merged = merge_questions(all_questions)
    print(f"\ntotal generated: {len(all_questions)}  ->  merged: {len(merged)}")
    print(f"high-confidence (>=2 models): {sum(1 for m in merged if m.agreement >= 2)}\n")
    for m in merged:
        models = ", ".join(sorted(s.split("/")[-1] for s in m.source_models))
        print(f"  [agree {m.agreement}] ({m.question_type}) {m.question}")
        print(f"            from: {models}")


if __name__ == "__main__":
    main()
