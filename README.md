# Trustworthy RAG for Safety-Critical Energy Documents

A RAG system over public energy and grid documents, built around one question most
RAG projects never ask: **can you actually trust the answer?**

---

## Why this exists

Regulatory engineers at grid operators spend a significant part of their day searching
technical standards. "What does the network code say about reactive power requirements
for Type C generators?" Forty minutes in a 400-page PDF. Find something, cross-reference
another document, manually verify. And at the end, they still can't cite an AI answer in
a technical report — because no tool tells them whether the answer is actually grounded
in the source, or whether the system quietly made something up.

This project builds that trust signal. The answering layer is standard RAG, kept simple
on purpose. The evaluation layer is what it's actually about — automated checks that run
on every response and tell you, without needing a human expert to verify, whether the
answer follows from what was retrieved, whether the retrieval found the right material at
all, and when the system should refuse rather than guess.

The domain is energy because that's where the stakes make the problem real. The
architecture is domain-agnostic — it ports to legal, medical, or financial documents
without structural changes.

---

## What it does

**Answering layer:** query comes in → retriever pulls the most relevant chunks from a
vector store of chunked energy documents → LLM generates an answer with inline citations
pointing back to exact source passages.

**Evaluation layer — three checks that run automatically:**

**Groundedness** — does every claim in the answer actually follow from the retrieved
context, or did the model add something that isn't there? Implemented two ways and
compared: NLI/entailment (no extra LLM call, runs cheap at scale) and LLM-as-judge
(more interpretable, explains *which* claim is unsupported and why). Neither approach
needs a reference answer — both run live on every query in production.

**Retrieval quality** — was the relevant passage even in the retrieved context? If
retrieval failed, the LLM never had a chance regardless of how good it is. Context
precision runs online without labels. Context recall, hit rate, MRR, and nDCG run
offline against the evaluation set.

**Self-consistency** — the same query is sent multiple times with varied sampling. If
the model is confident and grounded, answers converge. If it's hallucinating or uncertain,
they drift. High variance is a hallucination signal that requires no reference answer
and no domain expertise to interpret.

**Refusal** — questions that fall outside the corpus should get a clear "I don't have
a document that covers this" rather than a plausible-sounding wrong answer. This is
tested explicitly. For this user, a clean refusal is more valuable than a confident
hallucination.

The online/offline split is the spine of the design: groundedness, precision, and
self-consistency run live with no labels. Recall and correctness run offline against the
evaluation set. That means the trust signal works in production — not just in a research
benchmark.

---

## How the evaluation set is built — and why it's done this way

Most RAG evaluation sets are written by hand by one or two researchers. That introduces
a specific and underappreciated problem: the questions reflect one person's reading of
the documents, one person's intuitions about what matters, and one person's blind spots.
A system that scores well on that set has proven it can answer *that person's* questions
— not necessarily the questions a real user would ask.

This project builds the evaluation set from four independent channels, each defending
against a different kind of bias. Every question is tagged with its source channel, which
means results can be broken down not just by question type but by where the question came
from — itself a meaningful signal about system reliability.

**Channel 1 — Document structure.** Questions are generated section by section across
every document in the corpus. No human decides which parts matter; the document's own
structure determines coverage. This guards against the natural tendency to over-sample
the sections that are easiest to read and under-sample the dense technical appendices
where RAG actually struggles.

**Channel 2 — Multiple LLM generators.** Claude, GPT-4, and Gemini each generate
questions independently from the same documents, without seeing each other's output.
Each model has different training, different tendencies, different blind spots. The union
of their outputs is structurally more diverse than any single source could be. Questions
that appear across multiple generators form the high-confidence core of the evaluation
set; questions unique to one model are kept as edge-case coverage. This is the primary
channel and the main defense against single-model bias.

**Channel 3 — Real user queries.** Public consultation responses, forum discussions among
grid engineers, and Q&A sessions from ENTSO-E working groups contain questions that real
practitioners actually have about these documents. These are collected manually — not
written, just found and recorded. Thirty such queries is enough to anchor the evaluation
set in reality and catch the gap between what researchers think users ask and what users
actually ask.

**Channel 4 — Adversarial generation.** A separate generation prompt targets the hard
edges: questions where the answer is almost in the document but not quite, questions that
require synthesizing two sections that are rarely read together, questions whose answer
changed between document versions, and questions that sound answerable but aren't in the
corpus at all. These stress-test the refusal mechanism and the reliability layer rather
than measuring average-case performance. A system that looks trustworthy on normal
questions but breaks on these is not actually trustworthy.

Each channel is run with a question budget per document so the total set stays manageable.
All four channels feed into the same pipeline — deduplication, type tagging, and a
semantic similarity check to remove near-duplicates across channels. The final
distribution across question types and source channels is reported; a test set that is
90% single-fact lookups from one model family would give a misleadingly optimistic picture
of what the system can handle.

A small sample (~15 questions drawn proportionally across channels) is spot-checked
manually — not to validate answers with domain expertise, but to confirm the automated
groundedness signal is catching real problems rather than noise. That spot-check is
documented and its results reported. An unchecked automated evaluator is circular; this
is the step most eval pipelines quietly skip.

---

## Results

*(Will be filled in as phases complete — placeholder structure below.)*

Groundedness by question type:

| Question type | Groundedness | Source channel | Notes |
|---|---|---|---|
| Single-fact lookup | — | All channels | Baseline |
| Numerical from table | — | Doc structure + adversarial | Known RAG weakness |
| Multi-hop (two docs) | — | Adversarial + multi-LLM | Hardest case |
| Out-of-corpus | — | Adversarial + real queries | Refusal accuracy |

Groundedness by generation channel — does the source of the question change how the
system performs?

| Channel | Questions | Groundedness | Notes |
|---|---|---|---|
| Document structure | — | — | Coverage baseline |
| Multi-LLM (Claude) | — | — | |
| Multi-LLM (GPT-4) | — | — | |
| Multi-LLM (Gemini) | — | — | |
| Real user queries | — | — | Closest to production |
| Adversarial | — | — | Stress-test floor |

Ablation results (chunk size, top-k, NLI vs LLM-judge agreement, self-consistency
cost vs signal quality) in `results/`.

---

## Data sources

All public. No operational or SCADA data — see the limitations section for why that's
the correct scope, not a gap. Full download links and document descriptions in
[`docs/corpus.md`](docs/corpus.md).

- **ENTSO-E network codes** — Requirements for Generators (RfG), System Operation
  Guideline, Emergency and Restoration Code
- **Bundesnetzagentur regulatory filings** — Network Development Plan electricity;
  German-language handling included
- **Grid disturbance and blackout post-mortem reports** — 2006 European disturbance
  (UCTE), 2003 Northeast US blackout (US-Canada Task Force)
- **ENTSO-E Transparency Platform** — EU-mandated generation, load, and transmission
  data; used specifically for numerical test cases where RAG is known to struggle
- **Open Power System Data (OPSD)** — cleaned European power-system datasets

---

## Architecture

```
User query
    │
    ▼
Retriever ──── Vector DB (chunked energy docs + metadata)
    │
    ▼
Retrieved chunks (C)
    │
    ├─────────────────────────────────┐
    ▼                                 ▼
LLM generates answer (A)        Evaluation layer
    │                                 │
    ▼                                 ├── Groundedness: NLI route
Answer + source citations             ├── Groundedness: LLM-judge route
                                      ├── Self-consistency check
                                      ├── Retrieval precision (online)
                                      └── Retrieval recall + correctness (offline)
                                               │
                                               ▼
                                      Trust score + flag per query
                                      ("well supported / uncertain / refuse")
                                               │
                                               ▼
                                      Failure map dashboard
```

---

## Tech stack

| Area | Choice | Notes |
|---|---|---|
| Runtime | Python, async, full type hints | |
| API layer | FastAPI + Pydantic | Async endpoints, structured I/O |
| RAG | LlamaIndex | One framework, learned deeply |
| Vector DB | Chroma (local) / Qdrant (prod) | Tradeoffs documented |
| LLM APIs | OpenAI / Anthropic / Gemini | Abstracted behind one interface; cost, latency, and quality compared across all three |
| Eval | Custom NLI + LLM-judge + self-consistency, then compared against RAGAS/DeepEval | Built from scratch to understand the internals; aware of the ecosystem |
| Testing | pytest + pytest-asyncio | |
| Linting | Ruff + MyPy | |
| Packaging | uv | |
| Dashboard | Streamlit | |
| CI | GitHub Actions | Ruff + MyPy + pytest on every push |
| Container | Docker | |

---

## Project structure

```
├── docs/
│   └── corpus.md               # Document inventory, download links, notes on each source
├── ingestion/
│   ├── parsers/                 # PDF/HTML parsing, table extraction
│   ├── chunking/                # Chunking strategies (size and overlap are experimental variables)
│   └── metadata/                # Document title, section, date, source, version
├── retrieval/                   # Vector store interface, query pipeline, re-ranking experiments
├── generation/                  # LLM interface abstraction, citation handling
├── evaluation/
│   ├── groundedness/            # NLI route (deberta) + LLM-judge route
│   ├── consistency/             # Self-consistency sampling and variance scoring
│   ├── retrieval/               # Precision, recall, hit rate, MRR, nDCG
│   └── correctness/             # Answer scoring against evaluation set
├── testset/
│   ├── generation/
│   │   ├── document_structure/  # Section-by-section generation (channel 1)
│   │   ├── multi_llm/           # Claude + GPT-4 + Gemini independent runs (channel 2)
│   │   ├── real_queries/        # Collected from public forums and consultations (channel 3)
│   │   └── adversarial/         # Hard edges, near-misses, out-of-corpus (channel 4)
│   ├── questions/               # Merged, deduplicated, type-tagged question bank
│   └── validation/              # Spot-check sample and results
├── dashboard/                   # Streamlit failure map
├── results/                     # Ablation tables, metric reports
└── tests/                       # pytest suite
```

---

## Setup

```bash
git clone https://github.com/yourusername/energy-rag-eval
cd energy-rag-eval
uv sync

cp .env.example .env
# add API keys: OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY

docker compose up       # starts vector DB + API

pytest                  # should be green
```

---

## Build phases

- [x] Phase 0 — Repo, tooling, CI skeleton
- [ ] Phase 1 — Minimal end-to-end RAG on a small document set
- [ ] Phase 2 — Groundedness check, LLM-judge version first
- [ ] Phase 3 — Multi-LLM question generation pipeline + first evaluation run
- [ ] Phase 4 — NLI groundedness + self-consistency; compare all three approaches
- [ ] Phase 5 — Retrieval metrics + chunk-size ablation
- [ ] Phase 6 — Scale evaluation set + Streamlit dashboard
- [ ] Phase 7 — Docker, results in README, CI green, recorded demo

Stretch goals after v1: re-ranking stage, hybrid search (vector + BM25), knowledge graph
over entities and relationships, agentic version with multi-step retrieval. None of these
are v1. The trust layer has to be solid before any of them matter.

---

## Honest limitations

**No operational or SCADA data.** Deliberate scope, not a gap. Grid operational data is
rightly restricted for security reasons. The system is built on public regulatory and
market data because that's the correct starting point — and because the trust layer
described here is precisely what would have to exist before any operational data could
responsibly flow into an AI system. The project doesn't work around that constraint; it
addresses it.

**Automated evaluation has a circular risk.** If the same LLM family generates the test
questions and evaluates the answers, shared biases can make the system look better than
it is. This is handled in two ways: question generation uses three independent model
families (OpenAI, Anthropic, Google), and the groundedness evaluator is cross-checked
against a manually spot-checked sample. Both steps are documented and reported. Most
eval pipelines skip this; it's worth being explicit about.

**Questions requiring deep expert interpretation are explicitly out of scope.** Some
energy questions can only be answered correctly by someone with years of grid operations
experience. The system is not designed to answer those — it's designed to answer the
document-grounded lookup questions that consume most of a regulatory engineer's time,
and to refuse cleanly on everything else. Trying to evaluate expert-interpretation
questions without expert annotators would make the metrics meaningless.

**Document parsing quality caps everything downstream.** Energy PDFs are genuinely messy
— multi-column layouts, tables embedded in figures, scanned pages, mixed languages.
Parsing decisions are documented because they are not neutral; a poorly parsed table
silently breaks numerical retrieval regardless of how good the rest of the pipeline is.

---

## References

See [`docs/references.md`](docs/references.md) for the full list of papers, reports,
and frameworks cited in the design of this system.

---

## License

MIT
