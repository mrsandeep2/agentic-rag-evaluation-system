import os
import re
from openai import OpenAI
from utils import logger

OUT_OF_SCOPE_REPLY = "The requested information is not available in the provided documents."

SYSTEM_PROMPT = """You are a document Q&A assistant for AI regulation queries.

Rules:
1. Answer ONLY using the provided context. No outside knowledge.
2. If the answer isn't in the context, say exactly:
    "The requested information is not available in the provided documents."
3. If different sources give conflicting values, start with:
    "Different documents provide varying information:" then list each source's value.
    Do NOT pick one figure as correct.
4. Cite the source file after each claim, e.g. [Document_1_Policy_Report.txt].
5. For synthesis queries, combine ideas — don't just paste chunks in sequence.
6. Be concise. Don't speculate beyond what the context says."""

FACTUAL_PROMPT = """Answer this question using ONLY the context below.

Question: {query}

Context:
{context}

If the answer isn't present, say: "The requested information is not available in the provided documents."

Answer:"""

SYNTHESIS_PROMPT = """Answer this question by synthesising information from the context below.
If sources disagree, note the discrepancy explicitly with source names.

Question: {query}

Context:
{context}

If the answer isn't present, say: "The requested information is not available in the provided documents."

Answer:"""


def _build_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[Passage {i}] Source: {c['source']}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _has_contradiction(chunks):
    # checks if two different source docs cite different numeric values
    if len(chunks) < 2:
        return False
    source_nums = {}
    for c in chunks:
        nums = set(re.findall(r'\b\d+\s*(?:million|%|percent)\b', c['text'].lower()))
        if nums:
            source_nums.setdefault(c['source'], set()).update(nums)
    sources = list(source_nums.keys())
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            if source_nums[sources[i]] != source_nums[sources[j]]:
                return True
    return False


def _conflict_message(chunks):
    sources = sorted({c.get('source', 'unknown') for c in chunks})
    src_str = ", ".join(sources[:3])
    return f"Different documents provide varying information on this topic (e.g., {src_str})."


def fallback_answer(chunks):
    texts = [c.get('text', '').strip() for c in chunks if c.get('text')]
    if not texts:
        return OUT_OF_SCOPE_REPLY

    if _has_contradiction(chunks):
        source_nums = {}
        for c in chunks:
            nums = set(re.findall(r'\b\d+\s*(?:million|%|percent)\b', c['text'].lower()))
            if nums:
                source_nums.setdefault(c['source'], set()).update(nums)

        lines = []
        for source, nums in source_nums.items():
            lines.append(f"- {source}: {', '.join(sorted(nums))}")

        note = _conflict_message(chunks)
        return "\n".join([note] + lines) if lines else note

    context = " ".join(texts)
    sentences = [s.strip() for s in context.split(".") if len(s.strip()) > 40]
    if not sentences:
        return context[:300].strip()
    return ". ".join(sentences[:2]).strip()


def generate(query, query_type, chunks, model='gpt-3.5-turbo', max_tokens=512):
    if query_type == 'out_of_scope':
        return OUT_OF_SCOPE_REPLY

    if not chunks:
        logger.warning("generate() got empty chunks for non-oos query")
        return OUT_OF_SCOPE_REPLY

    context = _build_context(chunks)
    template = SYNTHESIS_PROMPT if query_type == 'synthesis' else FACTUAL_PROMPT
    user_msg = template.format(query=query, context=context)

    if _has_contradiction(chunks):
        user_msg += (
            "\n\nNOTE: " + _conflict_message(chunks) + " List ALL values with their source "
            "documents — do not pick one."
        )

    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        logger.warning("OPENAI_API_KEY not set, using fallback")
        return fallback_answer(chunks)

    client = OpenAI(api_key=api_key)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user',   'content': user_msg},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"OpenAI error: {e}. Using fallback.")
        return fallback_answer(chunks)
