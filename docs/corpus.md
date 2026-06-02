# Document Corpus — Download Instructions

All documents in this corpus are publicly available. No registration, payment, or
special access is required for any of them. Download links verified May 2026.

---

## Core regulatory documents (RAG corpus)

### 1. ENTSO-E Requirements for Generators (RfG) — Commission Regulation (EU) 2016/631

The primary grid connection code for power-generating modules across the EU. Numbered
articles, technical thresholds for Type A/B/C/D generators, fault ride-through
requirements, reactive power capability. Dense and specific — ideal for single-fact
and table-based test questions.

**Download (official EUR-Lex PDF, ~100 pages):**
```
https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32016R0631
```

**Also available as HTML (for section-by-section parsing):**
```
https://eur-lex.europa.eu/eli/reg/2016/631/oj/eng
```

**Notes:** Published in the Official Journal of the EU, 27 April 2016, L 112, p. 1.
Binding EU law. All articles numbered — good metadata extraction.

---

### 2. System Operation Guideline (SOGL) — Commission Regulation (EU) 2017/1485

Establishes harmonised rules for EU-wide transmission system operation and cross-border
TSO coordination. Covers operational security, load-frequency control, and data exchange.
120 pages; very dense technically.

**Download (official EUR-Lex PDF):**
```
https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32017R1485
```

**Also available as HTML:**
```
https://eur-lex.europa.eu/eli/reg/2017/1485/oj
```

**Notes:** OJ L 220, 25 August 2017. Good complement to the RfG — different document,
overlapping terminology, useful for multi-hop test cases.

---

### 3. Network Development Plan Electricity 2037/2045 — Bundesnetzagentur (German)

The German national grid development plan, produced by the four German TSOs
(50Hertz, Amprion, TenneT, TransnetBW) and approved by the Bundesnetzagentur.
In German. Key document for demonstrating German-language handling.

**Download (1st draft, ~500 pages, German):**
```
https://www.netzentwicklungsplan.de/sites/default/files/2025-12/NEP_2037_2045_2025_1_Entwurf.pdf
```

**Compact summary version (English available, ~60 pages):**
```
https://www.netzentwicklungsplan.de/en/nep-aktuell/netzentwicklungsplan-20372045-2025
```
→ Download "NDP compact 2037/2045 (2025), 2nd draft" from the linked page.

**Notes:** Use the compact English version first to verify parsing. Add the full German
version once German-language pipeline is confirmed working. Contains tables of
transmission projects, investment figures, and scenario assumptions — good for
numerical test cases.

---

## Blackout and disturbance reports (stress-test corpus)

These are the highest-value documents for the evaluation layer. They are factual,
highly structured, and contain both specific technical claims and multi-document
cross-references. Ideal for adversarial and multi-hop test questions.

### 4. Final Report on the August 14, 2003 Blackout — US-Canada Power System Outage Task Force

The definitive official investigation report of the 2003 Northeast US / Ontario blackout.
~250 pages. Chapters cover causes, cascade sequence, NERC standards violations, and
recommendations. Rich in specific factual claims about voltages, line trips, and timing.

**Download (NERC official copy):**
```
https://www.nerc.com/globalassets/our-work/reports/event-reports/august_2003_blackout_final_report.pdf
```

**Alternative (FERC partial copy, chapters 1–3):**
```
https://www.ferc.gov/sites/default/files/2020-05/ch1-3.pdf
```

**Notes:** US government document, public domain. No licensing concerns.
One of the most cited power system reports in existence.

---

### 5. Final Report — System Disturbance on 4 November 2006 — UCTE Investigation Committee

Official report on the European grid split of November 2006, which affected over
15 million households. Published by UCTE (the predecessor organisation to ENTSO-E).
Covers the cascade sequence starting from the E.ON Netz line disconnection in
northern Germany, TSO coordination failures, and recommendations.

**Download (ENTSO-E public archive, ~70 pages):**
```
https://www.entsoe.eu/fileadmin/user_upload/_library/publications/ce/otherreports/Final-Report-20070130.pdf
```

**Notes:** Published January 30, 2007. European focus — good complement to the 2003 US
report for multi-hop questions that require comparing incident causes and recommendations
across two events.

---

## Structured numerical data (for table-based test questions)

These are not RAG documents — they are used specifically to build hard evaluation
questions involving numbers, which is a known weakness of retrieval-based systems.

### 6. ENTSO-E Transparency Platform

EU-mandated public data: generation by fuel type, load, cross-border flows, balancing.
Bulk CSV download, no registration required, no download limit.

**Access:**
```
https://transparency.entsoe.eu
```

**API documentation:**
```
https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html
```

**What to download:** Actual generation per production type for Germany (DE), 2022–2024.
Use this to create questions like "What was Germany's solar generation on [date]?" — the
kind of numerical question RAG systems hallucinate on.

---

### 7. Open Power System Data (OPSD)

Cleaned, well-documented European power-system time series: load, generation, prices,
weather. Easier to work with than raw ENTSO-E data.

**Access:**
```
https://open-power-system-data.org
```

**Recommended dataset:** "Time series" package — hourly load and generation for Germany
and neighboring countries, 2006–2020.

---

## Download order (recommended)

Start with documents 1, 4, and 5. They are in English, publicly available without
any navigation, and together they cover the two main document types in the corpus:
regulatory standards (structured, numbered, prescriptive) and incident reports
(narrative, factual, time-sequenced). Once parsing is confirmed on these three,
add documents 2 and 3.

| Priority | Document | Why first |
|---|---|---|
| 1 | RfG (EU 2016/631) | English, numbered, single best seed document |
| 2 | 2003 Blackout Report | English, high-stakes, factual, public domain |
| 3 | 2006 UCTE Disturbance | English, European focus, complements 2003 report |
| 4 | SOGL (EU 2017/1485) | English, different document type, multi-hop test cases |
| 5 | NDP compact (English) | Verify English parsing before adding German version |
| 6 | NDP full (German) | Only after German pipeline confirmed |
