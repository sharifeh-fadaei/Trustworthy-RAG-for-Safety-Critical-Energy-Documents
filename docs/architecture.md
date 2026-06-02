# Project Architecture — Living Reference

This is the single map of the whole project: every folder, what it does, and how the
pieces connect. It is kept up to date as the project changes.

**Status legend:** ✅ built · 🔨 in progress · ⬜ planned

Last updated: Phase 0 complete.

---

## 1. The two-layer idea (read this first)

The whole project is two layers stacked on top of each other.

- **Layer 1 — Answering.** Standard RAG. A question goes in, relevant document chunks
  are retrieved, an LLM writes an answer with citations. This is the part everyone
  builds. Kept deliberately simple.
- **Layer 2 — Evaluation.** The actual contribution. For every answer, automated checks
  decide whether it can be trusted: is it grounded in the retrieved text, did retrieval
  find the right material, is the model self-consistent. Produces a trust score per query.

Everything in the folder tree below belongs to one of these two layers, or supports them
(data, test set, dashboard, config).

---

## 2. The core data object: the (Q, C, A) triple

One thing ties the whole system together. Every query produces three objects:

- **Q** — the Question asked
- **C** — the Context retrieved (the chunks the retriever pulled from the vector store)
- **A** — the Answer the LLM generated from Q and C

Layer 1 produces the triple. Layer 2 consumes it. When you read the data-flow schema in
section 5, the triple is what flows between the two layers. Remember this and the whole
architecture makes sense.

---

## 3. Folder tree

```
energy-rag-eval/
├── README.md                    ✅ Front door: what the project is and why
├── pyproject.toml               ✅ Single config: package, deps, ruff, mypy, pytest
├── .gitignore                   ✅ Excludes secrets, caches, data, vector store
├── .env.example                 ✅ Template of required API keys (no real values)
│
├── .github/
│   └── workflows/
│       └── ci.yml               ✅ Runs ruff + mypy + pytest on every push
│
├── docs/
│   ├── corpus.md                ✅ Every source document + download links
│   ├── references.md            ✅ Papers and frameworks behind design decisions
│   └── architecture.md          ✅ This file
│
├── src/
│   └── energy_rag/              ✅ The Python package — all real code lives here
│       └── __init__.py          ✅ Package version + placeholder (replaced in Phase 1)
│
│   ── (planned modules under src/energy_rag/, one per pipeline stage) ──
│
├── ingestion/                   ⬜ LAYER 1 — turns raw documents into searchable chunks
│   ├── parsers/                 ⬜ Read PDFs/HTML, pull out text and tables
│   ├── chunking/                ⬜ Split documents into passages (chunk size = experiment)
│   └── metadata/                ⬜ Tag each chunk: doc title, section, date, source, version
│
├── retrieval/                   ⬜ LAYER 1 — vector store + finding relevant chunks for a query
│
├── generation/                  ⬜ LAYER 1 — LLM interface, builds the answer + citations
│
├── evaluation/                  ⬜ LAYER 2 — the trust layer (the contribution)
│   ├── groundedness/            ⬜ Does the answer follow from the context?
│   │                                 two routes: NLI model + LLM-as-judge
│   ├── consistency/             ⬜ Ask same question N times, measure answer drift
│   ├── retrieval/               ⬜ Did retrieval find the right chunk? precision/recall/IR
│   └── correctness/             ⬜ Is the answer actually right? (offline, needs labels)
│
├── testset/                     ⬜ The evaluation question bank
│   ├── generation/
│   │   ├── document_structure/  ⬜ Channel 1: questions section-by-section per document
│   │   ├── multi_llm/           ⬜ Channel 2: Claude + GPT-4 + Gemini generate independently
│   │   ├── real_queries/        ⬜ Channel 3: real questions collected from public forums
│   │   └── adversarial/         ⬜ Channel 4: hard edges, near-misses, out-of-corpus
│   ├── questions/               ⬜ Merged, deduplicated, type-tagged question bank
│   └── validation/              ⬜ ~15-question manual spot-check of the auto-evaluator
│
├── dashboard/                   ⬜ LAYER 2 output — Streamlit "failure map"
│
├── results/                     ⬜ Ablation tables, metric reports
│
└── tests/                       ✅ pytest suite
    ├── __init__.py              ✅ Marks tests as a package
    └── test_smoke.py            ✅ Confirms package imports + tooling runs (Phase 1 replaces)
```

> Note: the pipeline-stage folders (ingestion, retrieval, etc.) are shown at the top level
> here to match the README. In code they will live as modules under `src/energy_rag/`
> (e.g. `src/energy_rag/ingestion/`). This file will be updated to the final layout once
> Phase 1 fixes it.

---

## 4. What each component does, and what it connects to

### Config and infrastructure (✅ all built in Phase 0)

| Component | Function | Connects to |
|---|---|---|
| `pyproject.toml` | Declares the package, dependencies, and config for ruff/mypy/pytest | Everything — defines how the project installs and is checked |
| `.github/workflows/ci.yml` | Runs the four quality checks automatically on every push | Reads `pyproject.toml`; runs `tests/` |
| `.gitignore` | Keeps secrets, caches, data, and the vector store out of git | Protects `.env`, `data/`, vector store dirs |
| `.env.example` | Shows which API keys are needed without exposing real ones | Copied to `.env`, read by `generation/` later |
| `tests/` | Confirms the code works | Imports `src/energy_rag/` |

### Layer 1 — Answering (⬜ Phase 1)

| Component | Function | Connects to |
|---|---|---|
| `ingestion/parsers/` | Reads a PDF/HTML document, extracts text and tables | Output goes to `chunking/` |
| `ingestion/chunking/` | Splits extracted text into passages. Chunk size and overlap are experimental variables tested later | Receives from `parsers/`, sends to `metadata/` |
| `ingestion/metadata/` | Attaches source info (document, section, date, version) to each chunk | Sends labelled chunks to `retrieval/` (the vector store) |
| `retrieval/` | Stores chunk vectors; given a question, returns the most similar chunks (this is **C**) | Receives chunks from ingestion; sends **C** to `generation/` and to `evaluation/retrieval/` |
| `generation/` | Sends question + **C** to an LLM; gets back the answer **A** with citations | Receives **C** from retrieval; produces the full (Q, C, A) triple for Layer 2 |

### Layer 2 — Evaluation (⬜ Phases 2, 4, 5)

| Component | Function | Connects to |
|---|---|---|
| `evaluation/groundedness/` | Splits **A** into claims, checks each against **C**. Two routes (NLI model, LLM-judge) compared | Consumes (C, A); outputs a groundedness score per answer |
| `evaluation/consistency/` | Re-runs the same **Q** several times, measures how much the answers vary | Consumes Q (and re-runs Layer 1); high variance = hallucination signal |
| `evaluation/retrieval/` | Checks whether **C** actually contained the right passage. Precision online; recall + IR metrics offline | Consumes (Q, C) online; (Q, C) + test-set labels offline |
| `evaluation/correctness/` | Compares **A** to a known reference answer. Offline only | Consumes A + test-set reference answers |

### Test set (⬜ Phase 3, scaled Phase 6)

| Component | Function | Connects to |
|---|---|---|
| `testset/generation/document_structure/` | Generates questions section-by-section so coverage follows the document, not human preference | Feeds `testset/questions/` |
| `testset/generation/multi_llm/` | Three LLMs generate questions independently; defends against single-model bias | Feeds `testset/questions/` |
| `testset/generation/real_queries/` | Real questions collected from public forums/consultations; anchors the set in reality | Feeds `testset/questions/` |
| `testset/generation/adversarial/` | Deliberately hard questions; stress-tests refusal and the trust layer | Feeds `testset/questions/` |
| `testset/questions/` | The merged, deduplicated, type-tagged question bank | Read by `evaluation/` (offline checks) |
| `testset/validation/` | ~15 questions hand-checked to confirm the auto-evaluator catches real problems | Validates `evaluation/groundedness/` |

### Output (⬜ Phases 6, 7)

| Component | Function | Connects to |
|---|---|---|
| `dashboard/` | Streamlit app showing per-query Q/C/A, the trust scores, and the aggregate failure map | Reads scores from `evaluation/` and `results/` |
| `results/` | Stored ablation tables and metric reports (chunk size, top-k, NLI vs judge) | Written by `evaluation/`, read by `dashboard/` and README |

---

## 5. Data-flow schema (how it all connects)

```
                          ┌─────────────────────────────┐
                          │   DOCUMENTS (docs/corpus.md) │
                          │   RfG, blackout reports, ... │
                          └──────────────┬──────────────┘
                                         │
                  ┌──────────────────────▼───────────────────────┐
                  │  LAYER 1 — ANSWERING                          │
                  │                                               │
                  │  ingestion/parsers   → raw text + tables      │
                  │  ingestion/chunking  → passages               │
                  │  ingestion/metadata  → labelled chunks        │
                  │            │                                  │
                  │            ▼                                  │
                  │  retrieval/  (vector store) ◄── Question Q    │
                  │            │                                  │
                  │            ▼                                  │
                  │  retrieved chunks  = C                        │
                  │            │                                  │
                  │            ▼                                  │
                  │  generation/  (LLM)  →  Answer A + citations  │
                  └────────────┬──────────────────────────────────┘
                               │
                               │   the (Q, C, A) triple
                               │
                  ┌────────────▼──────────────────────────────────┐
                  │  LAYER 2 — EVALUATION                          │
                  │                                                │
                  │  groundedness/  (A vs C)   ── online, no label │
                  │  consistency/   (re-run Q) ── online, no label │
                  │  retrieval/     (C vs Q)   ── precision online │
                  │                            ── recall offline   │
                  │  correctness/   (A vs ref) ── offline only     │
                  │            │                                   │
                  │            ▼                                   │
                  │  trust score + flag per query                 │
                  │  ("well supported / uncertain / refuse")      │
                  └────────────┬───────────────────────────────────┘
                               │
        ┌──────────────────────┴───────────────┐
        ▼                                       ▼
  results/  (metric tables)            dashboard/  (failure map)


  TEST SET (feeds the offline checks in Layer 2):

  documents ─┬─► document_structure ─┐
             ├─► multi_llm ───────────┤
             ├─► real_queries ────────┼─► questions/ (merged, tagged) ─► evaluation/
             └─► adversarial ─────────┘            │
                                                   └─► validation/ (spot-check)
```

### How to read the schema in one sentence
Documents become chunks in a vector store; a question retrieves chunks (C); the LLM turns
Q + C into an answer (A); then Layer 2 takes the (Q, C, A) triple and scores how much that
answer can be trusted — with the test set supplying labels for the checks that need them.

---

## 6. Build phase ↔ component map

Which folders get built in which phase, so this file and the README phase list stay aligned.

| Phase | Builds | Folders touched |
|---|---|---|
| 0 ✅ | Repo, tooling, CI | root config, `.github/`, `src/energy_rag/`, `tests/`, `docs/` |
| 1 ⬜ | Minimal end-to-end RAG | `ingestion/`, `retrieval/`, `generation/` |
| 2 ⬜ | Groundedness (LLM-judge first) | `evaluation/groundedness/` |
| 3 ⬜ | Multi-LLM question generation + first run | `testset/generation/`, `testset/questions/` |
| 4 ⬜ | NLI groundedness + self-consistency | `evaluation/groundedness/`, `evaluation/consistency/` |
| 5 ⬜ | Retrieval metrics + chunk-size ablation | `evaluation/retrieval/`, `results/` |
| 6 ⬜ | Scale test set + dashboard | `testset/`, `dashboard/` |
| 7 ⬜ | Docker, results, demo | root, `results/`, README |

---

## 7. Update log

- **Phase 0** — Repo scaffold built and verified (ruff, mypy, pytest all green). Config,
  CI, package skeleton, smoke test, and docs (corpus, references, architecture) in place.
  Pipeline-stage folders are planned, not yet created.
