# Agentic RAG — AI Regulation Q&A

An agentic Retrieval-Augmented Generation system over a corpus of AI regulation documents. For each query the system decides **how** to answer — not just what to retrieve.

> Routing logic is rule-based and fully explainable, ensuring transparency in decision-making.

---

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."    # or put in .env file

python ingestion.py               # build FAISS index once
python main.py                    # interactive REPL
python main.py --query "What is the EU AI Act?"
python evaluator.py               # full evaluation → results.csv
```

---

## Dataset

Four intentionally imperfect AI regulation documents included in `data/`:

| File | Source type | Notes |
|------|------------|-------|
| `Document_1_Policy_Report.txt` | Policy report (ITPI, March 2024) | Cites EU penalties as 30M€/6% — **older draft figures** |
| `Document_2_News_Article.txt` | News article (TechPolicy Weekly, April 2024) | Cites 35M€/7%; notes figures differ from earlier drafts |
| `Document_3_Stakeholder_Memo.txt` | Internal advocacy memo (CRAID, Feb 2024) | UK regulation; coalition positions; frontier model threshold |
| `Document_4_Technical_Brief.txt` | Technical brief (Engineering team, Jan 2024) | Most detailed; 35M/7% prohibited, 15M/3% high-risk; **explicitly calls out 30M/6% as draft** |

**Known contradiction**: EU AI Act penalty figures differ across documents. The system surfaces all values rather than choosing one.

---

## System Architecture

```
User Query
    │
    ▼  get_top_score(query)
    │  └─ FAISS cosine similarity, single lookup for routing gate
    │
    ▼  classify_query(query, similarity_score)
    │  ├─ Stage 1: keyword scan
    │  │    synthesis keywords → "synthesis"
    │  │    factual keywords   → "factual"
    │  │    no match           → "out_of_scope"
    │  └─ Stage 2: confidence gate (applied AFTER keyword scan)
    │       score < 0.30  →  override to "out_of_scope"
    │
    ▼  retrieve(query, top_k)
    │  ├─ factual   → top_k = 1
    │  ├─ synthesis → top_k = 3
    │  └─ out_of_scope → skip (no retrieval)
    │
    ▼  generate(query_type, chunks)
    │  ├─ factual/synthesis  → GPT-3.5-turbo, temp=0, grounded prompt
    │  │   contradiction?    → inject "list ALL values" instruction
    │  └─ out_of_scope       → fixed refusal string (no API call)
    │
    └── Answer + routing reasoning + chunk previews printed to stdout
```

---

## Chunking Strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Unit | Words | Deterministic, model-agnostic |
| Chunk size | 400 words | Captures one complete regulatory section without blending adjacent topics |
| Overlap | 80 words (20%) | Penalty figures and their risk-tier headers always co-occur in at least one chunk |

Character-based splitting was rejected because regulatory documents use inconsistent sentence lengths, numbered lists, and bullet structures that break naive splitters.

---

## Routing Logic

Classification is **100% rule-based — no LLM involvement**.

### Stage 1 — Keyword Scan

**Synthesis** keywords checked first (higher specificity):

| Match type | Examples |
|-----------|---------|
| Substring | `compare`, `difference`, `impact`, `relationship`, `combine` |
| Regex | `how do/does`, `what are the challenges`, `across different` |

**Factual** keywords checked second:

| Match type | Examples |
|-----------|---------|
| Substring | `what is`, `define`, `who `, `when `, `where ` |
| Regex | `what are`, `which act`, `when was`, `what is the threshold` |

**Fallback** → `out_of_scope`

### Stage 2 — Confidence Gate (applied AFTER keyword scan)

If the top FAISS cosine similarity score is **< 0.30**, the classification is overridden to `out_of_scope`. This prevents answers on topics not present in the corpus, even when synthesis/factual keywords are present in the query.

Every routing decision returns a `reasoning` string (visible in CLI output and CSV).

---

## Contradiction Handling

When multiple retrieved chunks from different source documents contain conflicting numeric values, the generator receives an explicit instruction:

> "List ALL values with their source documents. Do NOT pick one as authoritative."

Designed specifically for the penalty-figure contradiction in this dataset.

## Reliability

The system includes a fallback generation mechanism to ensure it continues working even if external API calls fail.
The generator enforces strict out-of-scope responses, handles conflicting sources explicitly, and falls back to a grounded local summary if API calls fail.

---

## Evaluation Methodology

Run: `python evaluator.py`

### Test set (15 queries)
- 5 **Factual**: single-fact questions directly answerable from one chunk
- 5 **Synthesis**: multi-source questions requiring aggregation or comparison
- 5 **Out of scope**: questions entirely absent from the corpus

### Metrics

| Column | Description |
|--------|-------------|
| `routing_correct` | 1 if predicted type == expected type |
| `retrieval_score` | Cosine similarity of top retrieved chunk (0 for oos) |
| `answer_score` | Cosine similarity vs reference answer (oos: exact match 0/1) |
| `rouge1_f1` | ROUGE-1 F1 vs reference (extended) |
| `kw_overlap` | Token overlap score vs reference (extended) |
| `oos_exact_match` | 1 if refusal string matches exactly |

---

## Results Summary

*(Auto-generated after running `python evaluator.py`)*

Expected behaviour:
- Routing accuracy: ~80–87% (known misclassification: "what are" → factual for enumeration queries — documented in FAILURES.md)
- OOS exact match: 100% (fixed constant — no LLM call)
- Contradiction test (S4): system should prefix answer with "Different documents provide varying information:"

---

## Limitations

1. `\bwhat\s+are\b` over-matches factual for enumeration questions that require synthesis
2. Factual `top_k=1` hides the penalty contradiction unless the query is routed as synthesis
3. Cosine similarity threshold (0.30) may reject indirect/conversational phrasings of valid topics
4. No coreference resolution for follow-up queries with pronouns
5. English only

See `FAILURES.md` for detailed root-cause analysis of each limitation.
