import re

SCORE_THRESHOLD = 0.30

SYNTHESIS_EXACT = [
    "compare", "difference", "impact", "relationship", "combine",
    "comparison", "contrast", "similarities", "implication",
    "convergence", "divergence", "approaches", "challenge",
    "evolv", "tension", "tradeoff", "trade-off",
    "harmoniz", "harmonise", "coordinat",
    "fragmentation", "inconsisten",
]

SYNTHESIS_REGEX = [
    r'\bhow\s+do[es]*\b', r'\bhow\s+have\b', r'\bhow\s+has\b',
    r'\bhow\s+would\b', r'\bhow\s+might\b',
    r'\bwhat\s+are\s+the\s+(key\s+)?(differences?|implications|effects|challenges|obstacles|barriers)\b',
    r'\bwhich\s+(countries|regions|approaches|jurisdictions)\b',
    r'\bacross\s+(multiple|different|various)\b',
    r'\bboth\b.*\band\b',
    r'\bwhat\s+are\s+the\s+main\b',
    r'\bwhat\s+factors\b',
    r'\bin\s+general\b',
    r'\boverall\b',
    r'\bface\s+in\b',
    r'\bposed\s+by\b',
    r'\bdifficulties\b',
]

FACTUAL_EXACT = [
    "what is", "define", "who ", "when ", "where ",
    "definition", "identify", "list the",
]

FACTUAL_REGEX = [
    r'\bwhat\s+are\b',
    r'\bwho\s+(is|are)\b',
    r'\bwhen\s+(was|did|is)\b',
    r'\bwhere\s+(is|was|are)\b',
    r'\bwhich\s+(act|law|regulation|article|body|agency)\b',
    r'\bwhat\s+year\b',
    r'\bwhen\s+was\b',
    r'\bwhat\s+is\s+the\s+(purpose|goal|threshold|penalty|fine|frontier)\b',
    r'\bname\s+(the|a)\b',
]


def _match_exact(q, terms):
    for t in terms:
        if t in q:
            return t
    return None


def _match_regex(q, patterns):
    for p in patterns:
        if re.search(p, q):
            return p
    return None


def classify_query(query, similarity_score):
    q = query.lower().strip()
    steps = []

    # keyword scan (synthesis first)
    syn = _match_exact(q, SYNTHESIS_EXACT) or _match_regex(q, SYNTHESIS_REGEX)
    if syn:
        label = "synthesis"
        steps.append(f"synthesis keyword: '{syn}'")
    else:
        fac = _match_exact(q, FACTUAL_EXACT) or _match_regex(q, FACTUAL_REGEX)
        if fac:
            label = "factual"
            steps.append(f"factual keyword: '{fac}'")
        else:
            label = "out_of_scope"
            steps.append("no matching keywords")

    # low score overrides keyword match
    steps.append(f"score={similarity_score:.3f}")
    if similarity_score < SCORE_THRESHOLD:
        steps.append(f"low similarity → out_of_scope")
        label = "out_of_scope"

    return label, " | ".join(steps)
