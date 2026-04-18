# Failure Analysis

Three specific failure cases identified from this dataset, with root causes and targeted fixes.

---

## Failure 1: Missing Synthesis Keyword Causes Misrouting of "Challenges" Query

### Query
> "What challenges do regulators and industry face in AI governance?"

### What Failed
This query was classified as **`out_of_scope`** despite the answer being directly present across Documents 1, 2, and 3. The router scanned for synthesis keywords (`compare`, `difference`, `impact`, `relationship`, `combine`) and factual keywords (`what is`, `define`, etc.) — neither matched. Without a keyword hit and with no score-based override (the topic is in-corpus so score ≈ 0.66), the fallback branch fired.

### Root Cause
The initial synthesis keyword list was calibrated against comparative and definitional query patterns. "Challenges" is a multi-source enumeration keyword — answering it well requires combining information across documents — but it wasn't included in the keyword list. This is a coverage gap in the router, not a logic error.

### Fix Applied
Added `"challenge"` to `SYNTHESIS_EXACT`. Because Python substring matching checks `"challenge" in query_lower`, this catches `"challenges"`, `"challenging"`, and `"challenge"` in a single entry. Also added `\bface\s+in\b` to `SYNTHESIS_REGEX` to catch the phrasing pattern "face in [domain]".

### Generalised Lesson
The keyword list must be grown from *actual query failures*, not anticipated patterns. Any query that requires combining information from multiple document sections — including enumerations, obstacle lists, and requirement compilations — is synthesis even if it doesn't use the word "compare".

---

## Failure 2: Factual top_k=1 Hides the Penalty Contradiction

### Query
> "What are the EU AI Act penalties?"

### What Failed
This query matches `\bwhat\s+are\b` and is routed as **factual** with `top_k=1`. The single retrieved chunk may be from **Document_1_Policy_Report** (30M€/6%) or from **Document_4_Technical_Brief** (35M€/7%), depending on FAISS ranking. With only one chunk, the contradiction-detection logic in `generator.py` (which requires chunks from two different sources) never fires. The model presents one figure with false confidence.

### Root Cause
The factual classification collapses a multi-source conflict into a single chunk. The contradiction guard requires `len(set(sources)) >= 2` in the retrieved set, which is impossible with `top_k=1`. The routing decision is not wrong (it *is* a factual-style query) but the `top_k` assignment is too conservative for queries whose answer is known to be contested.

### How to Improve
Add a **domain-sensitive `top_k` override**: if a factual query's text contains any of `["penalt", "fine", "turnover", "million", "percent", "%"]`, force `top_k=3` to ensure multi-source context is always available. This preserves the factual classification (single-answer intent) while enabling contradiction detection.

```python
PENALTY_TERMS = {"penalt", "fine", "turnover", "million", "%", "percent"}
if query_type == 'factual' and any(t in query.lower() for t in PENALTY_TERMS):
    k = 3  # override to surface potential contradictions
```

---

## Failure 3: Indirect Phrasing Falls Below Cosine Similarity Threshold

### Query
> "Tell me about accountability mechanisms in the documents."

### What Failed
The phrase "accountability mechanisms" appears verbatim in Document_1_Policy_Report ("Accountability mechanisms for high-stakes decisions"). However, the embedding for the colloquial prefix "Tell me about ... in the documents" shifts the query vector away from regulatory text. The top FAISS score is approximately 0.24 — below the 0.30 threshold — so the confidence gate overrides to `out_of_scope`.

### Root Cause
Two compounding issues:
1. Conversational framing ("Tell me about", "Can you explain", "I'd like to know") pulls embedding vectors toward conversational corpora where the model was trained, reducing overlap with formal regulatory language.
2. The 0.30 threshold was calibrated on direct queries ("What are accountability mechanisms?"). It is too strict for paraphrase-heavy or indirect phrasings.

### How to Improve
**Query normalisation pre-step**: before computing the similarity score, strip common conversational prefixes using a small regex:
```python
STRIP_PREFIXES = re.compile(
    r'^(tell me about|can you (explain|describe|tell me)|'
    r'i.?d like to know|explain|describe)\s+', re.I
)
normalised = STRIP_PREFIXES.sub('', query).strip()
top_score = get_top_score(normalised, index, chunks)
```
This brings "Tell me about accountability mechanisms" → "accountability mechanisms in the documents" → much higher similarity score. Alternatively, lower the threshold to 0.22 for queries that contain 2+ known domain keywords (regulation, AI, governance, compliance, EU, US, China).

---

## Summary Table

| # | Query | Type | Root Cause | Fix |
|---|-------|------|------------|-----|
| 1 | "What challenges..." | Routing gap | `"challenge"` not in keyword list | Added to `SYNTHESIS_EXACT`; fix applied ✓ |
| 2 | "What are EU penalties?" | top_k too small | `top_k=1` prevents contradiction detection | Domain-sensitive `top_k` override |
| 3 | "Tell me about accountability..." | Threshold too strict | Conversational prefix shifts embedding | Query normalisation + adaptive threshold |
