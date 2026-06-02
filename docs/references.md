# References

Papers, reports, and frameworks that informed the design of this system.
Grouped by the part of the architecture they relate to.

---

## Evaluation methodology — reference-free and faithfulness evaluation

**ES, Gao et al. — RARR: Researching and Revising What Language Models Say (2023)**
Introduced the approach of decomposing LLM outputs into atomic claims and verifying
each independently against retrieved evidence. The claim-level decomposition used in
the LLM-as-judge groundedness check follows this pattern.
```
https://arxiv.org/abs/2210.08726
```

**Min et al. — FActScoring: Fine-grained Atomic Evaluation of Factual Precision (2023)**
Established the atomic claim verification framework for factuality evaluation — the
conceptual basis for the NLI groundedness route.
```
https://arxiv.org/abs/2305.14251
```

**Manakul et al. — SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection (2023)**
Introduced self-consistency sampling as a hallucination signal: querying the same
question multiple times and measuring answer variance. Basis for the self-consistency
check in this project.
```
https://arxiv.org/abs/2303.08896
```

**Es et al. — RAGAS: Automated Evaluation of Retrieval Augmented Generation (2023)**
Framework for automated RAG evaluation covering faithfulness, answer relevance, context
precision, and context recall. Used as a comparison baseline for the custom eval layer.
```
https://arxiv.org/abs/2309.15217
```

**Saad-Falcon et al. — ARES: An Automated Evaluation Framework for RAG Systems (2024)**
Trains lightweight classifiers for context relevance, answer faithfulness, and answer
relevance. Informed the design of the retrieval quality checks.
```
https://arxiv.org/abs/2311.09476
```

---

## Evaluation methodology — synthetic test set generation

**Guo et al. — Evaluating Large Language Models: A Comprehensive Survey (2023)**
Survey covering evaluation strategies including synthetic data generation and the
circular evaluation problem (using the same model family to generate and evaluate).
Informed the multi-LLM generation approach and the decision to cross-validate with
a spot-check sample.
```
https://arxiv.org/abs/2310.19736
```

**Chang et al. — A Survey on Evaluation of Large Language Models (2024)**
Reviews reference-free and reference-based evaluation methods. Specifically covers
the limitations of single-annotator test sets and synthetic generation bias.
```
https://arxiv.org/abs/2307.03109
```

---

## RAG system design

**Lewis et al. — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2020)**
The original RAG paper. Establishes the retrieve-then-generate paradigm that this
project's answering layer is built on.
```
https://arxiv.org/abs/2005.11401
```

**Gao et al. — Retrieval-Augmented Generation for Large Language Models: A Survey (2024)**
Comprehensive survey of RAG architectures, chunking strategies, retrieval methods,
and evaluation approaches. Used for architecture decisions in the answering layer.
```
https://arxiv.org/abs/2312.10997
```

---

## NLI models for groundedness

**He et al. — DeBERTa: Decoding-enhanced BERT with Disentangled Attention (2021)**
The DeBERTa model family, specifically `cross-encoder/nli-deberta-v3-base` on
HuggingFace, is used for the NLI/entailment route of the groundedness check.
```
https://arxiv.org/abs/2006.03654
```
HuggingFace model card:
```
https://huggingface.co/cross-encoder/nli-deberta-v3-base
```

---

## Energy domain — LLMs and reliability

**Huang et al. — A Survey of Large Language Models for Energy Systems (2024)**
Documents the gap this project addresses: hallucination, reliability, and faithfulness
are named as the primary unsolved problems for LLMs in energy use cases.
```
https://arxiv.org/abs/2407.10371
```

---

## Primary source documents (corpus)

**Commission Regulation (EU) 2016/631 — Requirements for Generators (RfG)**
European Commission, Official Journal of the EU, L 112, 27 April 2016.
```
https://eur-lex.europa.eu/eli/reg/2016/631/oj/eng
```

**Commission Regulation (EU) 2017/1485 — System Operation Guideline (SOGL)**
European Commission, Official Journal of the EU, L 220, 25 August 2017.
```
https://eur-lex.europa.eu/eli/reg/2017/1485/oj
```

**Final Report on the August 14, 2003 Blackout in the United States and Canada**
US-Canada Power System Outage Task Force, April 2004.
```
https://www.nerc.com/globalassets/our-work/reports/event-reports/august_2003_blackout_final_report.pdf
```

**Final Report: System Disturbance on 4 November 2006**
UCTE Investigation Committee, January 2007.
```
https://www.entsoe.eu/fileadmin/user_upload/_library/publications/ce/otherreports/Final-Report-20070130.pdf
```

**Network Development Plan Electricity 2037/2045 (2025)**
50Hertz, Amprion, TenneT, TransnetBW / Bundesnetzagentur, December 2025.
```
https://www.netzentwicklungsplan.de/en/nep-aktuell/netzentwicklungsplan-20372045-2025
```

**ENTSO-E Transparency Platform**
European Network of Transmission System Operators for Electricity.
```
https://transparency.entsoe.eu
```

**Open Power System Data**
```
https://open-power-system-data.org
```
