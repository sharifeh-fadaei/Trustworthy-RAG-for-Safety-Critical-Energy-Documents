# Project Spec — Trustworthy RAG for Safety-Critical Energy Documents

> A production-grade Retrieval-Augmented Generation system over public energy/grid
> documents, built around a **faithfulness-evaluation layer** that measures *when the
> system can and cannot be trusted* — and shows exactly where it breaks.

This document is a working scaffold. Some sections are solid and ready to build;
others are flagged **[OPEN — research needed]** because they require your own depth
work before they're implementation-ready. Treat the flags as your to-do list, not as
gaps in the plan.

---

## 1. The one-line pitch

> "Most teams build a RAG system and demo it. I built the layer that proves whether
> you can trust its answers — in a domain where a wrong answer has real consequences."

## 2. Why this project (the narrative)

The engineering substance is domain-agnostic — the same architecture works for legal,
medical, or financial documents. Energy is the chosen proving ground for three reasons:

1. **The gap is real and documented.** Surveys and recent papers (2025–2026) on LLMs in
   energy systems repeatedly name the same unsolved problems: hallucination, reliability,
   faithfulness, and explainability in safety-critical use. Many systems exist
   (e.g. agentic grid-analysis tools); rigorous *trust evaluation* of them does not.
2. **The conservatism is the justification, not the obstacle.** Energy is among the last
   fields to adopt AI *because* it's safety-critical and can't tolerate unreliability. A
   faithfulness-evaluation system is precisely the thing that conservatism demands before
   it will ever say yes. The project doesn't fight the reluctance — it answers it.
3. **Personal narrative.** (Interview gold.) Three years ago an energy manager explained
   that AI wasn't reliable enough for their field. This project builds a system that
   *measures* that reliability and maps where it fails. Interviewers remember stories.

## 3. Scope — and explicit non-scope

This boundary is deliberate. State it confidently in interviews; do not let scope creep.

**In scope (v1):**
- Public, regulation-mandated documents and aggregated market data.
- A working RAG answering pipeline.
- An automated reliability/evaluation layer (the differentiator).
- A failure-map report/dashboard.

**Explicitly NOT in scope (and why):**
- Real-time operational/SCADA data, distribution topology, customer-level consumption —
  rightly restricted for security reasons. The contribution is the *trust layer* that has
  to exist before that operational core could ever open up.
- Knowledge graphs, hybrid search, multi-agent orchestration — these are **deferred
  stretch goals** (Section 12), not v1. Protect the core scope first.

**Interview-ready answer to "did you have real grid operational data?"**
> "No — and that's the correct scope. I used public regulatory and market data because the
> operational core is rightly restricted. My contribution is the trust layer that has to
> exist before that core ever opens."

---

## 4. Data sources (all public)

### Document corpus (for the RAG / faithfulness side)
- Grid codes and network codes (ENTSO-E, national TSOs).
- Regulatory filings and publications (e.g. German Bundesnetzagentur — bonus: lets you
  demonstrate German-language handling for German-market roles).
- Equipment / interconnection standards (IEC, IEEE summaries — check licensing).
- Public blackout / grid-disturbance post-mortem reports (high-stakes, factual, ideal
  trust-test material). **[OPEN — verify which reports are openly downloadable, e.g. the
  recent Iberian peninsula blackout investigation, 2003 Northeast US, 2006 European
  disturbance.]**

### Structured / aggregated data (optional, for numeric-grounding tests)
- **ENTSO-E Transparency Platform** — EU-mandated public data on generation, load,
  transmission, balancing; bulk CSV download, no download limit, mostly free to use
  without permissions. REST API available.
- **Open Power System Data (OPSD)** — cleaned, documented European power-system datasets.
- **HuggingFace `opsdata`** (and similar) — ready-made 10+ year load/generation/price/
  weather series including Germany; good for table-and-number questions.

> Use structured data specifically to build the *hard* test cases (numbers, tables) where
> RAG systems are known to break — see Section 7.

---

## 5. System architecture

```mermaid
flowchart TD
    subgraph L1[Layer 1 — Answering system]
        A[User query Q] --> B[Retriever]
        DOCS[(Vector DB of chunked energy docs)] --> B
        B --> C[Retrieved chunks C]
        C --> D[LLM]
        A --> D
        D --> E[Answer A + citations]
    end

    subgraph L2[Layer 2 — Reliability layer  ⟵ the differentiator]
        E --> G1[Groundedness check]
        C --> G1
        C --> G2[Retrieval-quality check]
        A --> G3[Answer-correctness check]
        REF[(Golden test set)] --> G2
        REF --> G3
        G1 --> SCORE[Per-answer trust score + flag]
        G2 --> SCORE
        G3 --> SCORE
    end

    SCORE --> MAP[Failure map / dashboard]
```

The thing to internalize: **Layer 1 is what everyone builds. Layer 2 is the project.**

---

## 6. Layer 1 — the answering system (briefly)

Standard RAG, built cleanly:
1. **Ingestion:** parse PDFs/HTML, clean, extract metadata (doc title, section, date,
   source). Tables need special handling — see [OPEN] in Section 7.
2. **Chunking:** split documents into passages. Chunk size and overlap are *experimental
   variables*, not fixed settings — you will test them and report the effect.
3. **Embedding:** convert chunks to vectors; store in a vector DB.
4. **Retrieval:** embed the query, pull top-k most similar chunks (C).
5. **Generation:** LLM answers using Q + C, with inline citations to source chunks.

Keep this layer deliberately simple so the eval layer is the star.

---

## 7. Layer 2 — the reliability layer (the core of the project)

For every query you produce three inspectable objects:
- **Q** — the question
- **C** — the retrieved chunks (the "context")
- **A** — the generated answer

Three distinct checks run over them.

### Check 1 — Groundedness (anti-hallucination)
*Does every claim in A actually follow from C?*

Two implementations — **build both and compare them**; that comparison is itself a result:

- **NLI / entailment route (ML-heavy, no extra LLM call, runs cheap at scale):**
  - Split A into atomic sentences/claims.
  - For each claim, run a Natural Language Inference model against C → label
    `entailment` / `neutral` / `contradiction`.
  - `neutral` or `contradiction` = unsupported = hallucination.
  - Groundedness score = supported claims ÷ total claims.
  - **[OPEN — choose the NLI model; benchmark a few. Decide claim-splitting method.
    Decide how to handle claims that need multiple chunks to support.]**
- **LLM-as-judge route (you've shipped this in your thesis):**
  - Give a separate LLM the context C and answer A; instruct it to decompose A into
    atomic claims and verify each against C, returning a verdict + justification per claim.
  - **[OPEN — judge prompt design, output schema, guarding against judge bias/leniency,
    measuring judge agreement with human labels on a sample.]**

**Key property — say this in interviews:** groundedness needs only Q, C, A — **no
reference answer**. So it runs *live in production*, where you'll never have labels. This
is the senior insight that separates online from offline evaluation.

### Check 2 — Retrieval quality
*Was the right information even in C? If retrieval failed, the LLM never had a chance.*

- **Online (no labels):** context precision — of the chunks pulled, how many are actually
  relevant to Q (can be judged by a model).
- **Offline (with a labeled test set):** context recall — did C contain the chunk(s) that
  hold the answer. With a known "correct chunk" per question, use classic IR metrics:
  hit rate, MRR, nDCG. (Your applied-math background lets you *defend* these, not just
  name them.)
- **[OPEN — define relevance labels; decide top-k; decide whether to add a re-ranking step
  and measure its effect.]**

### Check 3 — Answer correctness
*Is A actually right?* Requires a reference answer → **offline only**, on the test set.
- LLM-judge for semantic correctness (meaning matches gold answer), or
- F1 / exact-match for short factual answers.
- **[OPEN — correctness rubric; partial-credit handling.]**

### The offline/online split (the spine of the design)
| Check            | Needs reference answer? | Runs in production? |
|------------------|:-----------------------:|:-------------------:|
| Groundedness     | No                      | **Yes**             |
| Retrieval prec.  | No (model-judged)       | **Yes**             |
| Retrieval recall | Yes                     | Offline only        |
| Answer correctness| Yes                    | Offline only        |

---

## 8. The golden test set

The single most important asset, and the most laborious. Quality > quantity.

- Target ~150–250 questions with known correct answers and known source chunk(s).
- **Deliberately stratify by difficulty** so you can locate failure modes:
  - Single-fact lookup (easy).
  - Number/value pulled from a **table** (RAG is known to weaken here).
  - **Multi-hop** — answer requires combining two+ documents (RAG breaks hardest here).
  - Ambiguous / context-dependent phrasing.
  - Out-of-corpus questions (system should *refuse*, not hallucinate — test this).
- **[OPEN — sourcing strategy: hand-write from the documents, or semi-automate generation
  then human-verify. Decide split sizes per stratum.]**

---

## 9. The deliverable — the "failure map"

The deliverable is **not the chatbot**. It's the evidence. A report + dashboard showing
where the system is and isn't trustworthy. Example shape of findings (illustrative — your
real numbers go here):

- Single-fact lookups: ~95% faithful → fine.
- Numbers from tables: drops sharply → breaks here.
- Multi-hop (two docs): high hallucination rate → breaks badly.
- Chunk size 256 vs 512: retrieval miss-rate shifts measurably.
- Out-of-corpus questions: % correctly refused vs % hallucinated.

Plus ablations you ran: chunk size, top-k, with/without re-ranking, NLI-judge vs
LLM-judge agreement.

Dashboard: **Streamlit** (fast, demoable). Shows per-query Q/C/A, the three scores, the
trust flag, and the aggregate failure map.

---

## 10. Tech stack (chosen to double as resume fuel)

Every item here maps to a keyword your target roles (home24, Synergeticon, Holidu, Roche)
screen for. Building this project is what turns these from "rebuilding" to "solid."

- **Language/runtime:** Python, **async** (asyncio/async-await), **type hints**.
- **API:** **FastAPI** (async endpoints), **Pydantic** (data validation / structured I/O).
- **RAG:** LangChain *or* LlamaIndex (pick one, know it deeply), embeddings, vector DB
  (**Chroma** for local simplicity, or **Qdrant** for a more production feel).
- **LLM APIs:** OpenAI / Anthropic / Gemini (abstract behind one interface so you can
  benchmark across them — directly matches the "compare quality/latency/cost" job lines).
- **Eval:** build groundedness yourself (NLI + LLM-judge), **then** show you know the
  ecosystem — **RAGAS / DeepEval / TruLens**. ("Built it to understand it; aware of the
  tools" is the senior posture.)
- **Quality tooling:** **pytest** (+ pytest-asyncio), **Ruff**, **MyPy**, **uv** or
  **Poetry**. (Synergeticon lists these by name — having them in your repo closes most of
  the "3+ years" screen.)
- **Packaging/deploy:** **Docker**; optional cloud (AWS S3/Lambda or GCP) if time allows.
- **Dashboard:** Streamlit.
- **Repo hygiene:** clear README with the failure-map results up top, architecture diagram,
  reproducible setup, tests, CI (GitHub Actions running Ruff + MyPy + pytest).

---

## 11. Build phases (scoped against the "ambitious-then-unfinished" risk)

Small consistent steps. Each phase ends with something that works and is committable.
Do **not** start a phase before the previous one runs.

- **Phase 0 — Foundations:** repo, uv/Poetry, Ruff/MyPy/pytest, CI skeleton. One file runs.
- **Phase 1 — Minimal RAG:** ingest a *small* doc set, chunk, embed, retrieve, answer with
  citations. Crude but end-to-end.
- **Phase 2 — Groundedness check:** LLM-judge version first (you've done this before), on a
  handful of questions. This is the heart — get it working small.
- **Phase 3 — Golden test set v1:** ~30 questions across the difficulty strata. Run the
  pipeline; produce your first (ugly) failure numbers.
- **Phase 4 — NLI groundedness + comparison:** add the entailment route; compare to the
  judge. First real "result."
- **Phase 5 — Retrieval metrics:** add precision/recall, IR metrics, one ablation (chunk
  size).
- **Phase 6 — Scale the test set + dashboard:** grow to ~150–250 Qs; build the Streamlit
  failure map.
- **Phase 7 — Polish:** Docker, README with results, CI green, recorded demo.
- **Phase 8 (stretch only):** see Section 12.

> Rule: a rough thing that runs end-to-end beats a perfect component in isolation. Ship
> Phase 1 before optimizing anything.

## 12. Deferred stretch goals (NOT v1)

Pull these in only after Phases 0–7 are done and demoable. Each maps to specific job ads:
- **Re-ranking** stage in retrieval (cross-encoder) + measure the lift.
- **Hybrid search** (vector + keyword/BM25).
- **Knowledge graph** (Neo4j): entity/relationship extraction, graph traversal +
  vector hybrid. (Synergeticon "future scope," SynapSync.)
- **Agentic** version: tool use / function calling, multi-step retrieval, refusal logic.
  (Roche, Holidu.)
- **MCP** server wrapping the eval tools.

---

## 13. Metrics you will report (concrete)

- Groundedness % overall and **per difficulty stratum**.
- NLI-judge vs LLM-judge **agreement** (and agreement with a small human-labeled sample).
- Retrieval precision/recall, hit rate, MRR, nDCG.
- Answer correctness on the offline set.
- Refusal accuracy on out-of-corpus questions.
- Ablation tables: chunk size, top-k, re-ranking on/off, model A vs B (quality/latency/cost).

---

## 14. Interview talking points (rehearse these)

- "Layer 1 is what everyone demos; Layer 2 — proving trust — is the part production
  actually needs."
- "Groundedness needs no labels, so it runs live; correctness needs labels, so it's
  offline. That online/offline split is the design's spine."
- "The architecture is domain-agnostic — I proved it on energy because that's where trust
  matters most; it ports to legal, medical, finance unchanged."
- "I built the eval metrics from scratch to understand them, and I know the tooling
  (RAGAS/DeepEval/TruLens) that productionizes them."
- The energy-manager story → "I built the thing that answers his objection."

## 15. Honest risks & caveats

- **Test-set quality is the bottleneck.** A weak golden set makes every metric
  meaningless. Budget real time here; it's unglamorous and decisive.
- **LLM-judge reliability** — the judge can be wrong/lenient. You must validate it against
  human labels on a sample, or the whole eval is circular. (This is itself a great
  talking point about *evaluating the evaluator*.)
- **Document parsing** — energy PDFs are messy (tables, multi-column, scans). Parsing
  quality silently caps everything downstream.
- **Scope discipline** — the stretch goals are seductive. Finishing v1 beats a sprawling
  half-built v2.
- **Maturity** — this spec is a starting structure. The [OPEN] flags are where your own
  research and depth turn it from plausible into rigorous.

---

## 16. Immediate next 3 actions

1. Lock the document corpus: pick 5–10 real documents to start (one grid code + one or two
   blackout/disturbance reports is a strong, high-stakes seed set).
2. Set up Phase 0 (repo + tooling + CI). One commit.
3. Hand-write 10 test questions across the difficulty strata — by doing this you'll
   discover most of the [OPEN] decisions naturally.
