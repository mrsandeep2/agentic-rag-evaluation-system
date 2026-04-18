import os
import pandas as pd
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

from ingestion import load_index, ingest, MODEL_NAME
from retriever import retrieve, get_top_score
from router import classify_query
from generator import generate, OUT_OF_SCOPE_REPLY
from utils import logger

load_dotenv()

TEST_CASES = [

    # factual — single facts directly in the documents
    {
        'id': 'F1',
        'query': 'What is the EU AI Act?',
        'expected_type': 'factual',
        'expected_answer': (
            'The EU AI Act is a comprehensive legislative framework classifying AI '
            'systems into four risk tiers: unacceptable risk (banned), high risk '
            '(conformity assessment required), limited risk (transparency obligations), '
            'and minimal risk. It is the first major comprehensive AI law globally.'
        ),
        'reference_keywords': ['eu ai act', 'risk', 'classification', 'conformity'],
    },
    {
        'id': 'F2',
        'query': 'What is the frontier model threshold in the US Executive Order?',
        'expected_type': 'factual',
        'expected_answer': (
            'The frontier model threshold is 10^26 floating point operations (FLOPs). '
            'Developers of models trained above this threshold must report to the '
            'federal government and share red-team safety testing results before deployment.'
        ),
        'reference_keywords': ['10^26', 'flop', 'frontier'],
    },
    {
        'id': 'F3',
        'query': "When did China's generative AI regulations come into force?",
        'expected_type': 'factual',
        'expected_answer': 'August 2023.',
        'reference_keywords': ['august 2023', 'china'],
    },
    {
        'id': 'F4',
        'query': 'What are prohibited AI systems under the EU AI Act?',
        'expected_type': 'factual',
        'expected_answer': (
            'Prohibited systems include social scoring by governments, real-time '
            'remote biometric identification in public spaces, AI exploiting '
            'subconscious behaviour, and AI exploiting vulnerabilities of specific groups.'
        ),
        'reference_keywords': ['social scoring', 'biometric', 'subconscious'],
    },
    {
        'id': 'F5',
        'query': "What is the UK's current approach to AI regulation?",
        'expected_type': 'factual',
        'expected_answer': (
            'The UK will not pursue primary AI legislation in the near term, instead '
            'relying on existing sector regulators to apply their mandates to AI. '
            "This principles-based approach is supported by the CRAID coalition as "
            "a counterpoint to the EU's prescriptive model."
        ),
        'reference_keywords': ['uk', 'principles', 'existing regulators'],
    },

    # synthesis — need to combine info across multiple chunks/docs
    {
        'id': 'S1',
        'query': 'How do different countries compare in their approaches to AI regulation?',
        'expected_type': 'synthesis',
        'expected_answer': (
            'The EU adopted a comprehensive risk-based law with mandatory conformity '
            'assessments. The US uses sector-specific agency guidance and voluntary '
            'commitments under the Executive Order. China enacted targeted regulations '
            'on generative AI that took effect August 2023. The UK relies on existing '
            'regulators without new primary legislation.'
        ),
        'reference_keywords': ['eu', 'us', 'china', 'uk'],
    },
    {
        'id': 'S2',
        'query': 'What are the key differences between the EU AI Act and US AI policy?',
        'expected_type': 'synthesis',
        'expected_answer': (
            'The EU AI Act is binding legislation with mandatory conformity assessments '
            'and defined financial penalties, applying extraterritorially to any system '
            'deployed in the EU. US policy under the Executive Order is largely voluntary, '
            'sector-specific, and has no comparable extraterritorial reach or fixed penalty '
            'schedule.'
        ),
        'reference_keywords': ['eu', 'us', 'binding', 'voluntary', 'extraterritorial'],
    },
    {
        'id': 'S3',
        'query': 'What are the main technical documentation requirements for high-risk AI?',
        'expected_type': 'synthesis',
        'expected_answer': (
            'High-risk AI systems must document: system description and intended purpose, '
            'component and development process details, training data characteristics '
            '(sources, collection, preprocessing), validation and testing methodology, '
            'human oversight mechanisms, cybersecurity measures, and a post-market '
            'monitoring plan. Documentation must be updated on significant changes.'
        ),
        'reference_keywords': ['documentation', 'training data', 'human oversight', 'monitoring'],
    },
    {
        'id': 'S4',
        # deliberately tests contradiction handling — doc1 vs doc2/doc4 on penalty figures
        'query': 'How have the EU AI Act penalties been described across different documents?',
        'expected_type': 'synthesis',
        'expected_answer': (
            'Different documents provide varying information on penalties. '
            'Document_1_Policy_Report cites 30 million euros / 6% of global turnover. '
            'Document_2_News_Article and Document_4_Technical_Brief cite 35 million euros '
            '/ 7% for prohibited violations. Document_4 explicitly states the 30M/6% '
            'figures came from earlier drafts of the legislation.'
        ),
        'reference_keywords': ['30 million', '35 million', '6%', '7%'],
    },
    {
        'id': 'S5',
        'query': 'What challenges do regulators and industry face in AI governance?',
        'expected_type': 'synthesis',
        'expected_answer': (
            'Challenges include jurisdictional fragmentation creating complex compliance '
            'for global developers, ambiguous high-risk definitions, high conformity '
            'assessment costs, the pace of AI development outpacing legislation, '
            'uncertain enforcement mechanisms (especially in China), and the gap '
            'between published national AI strategies and actual enforceable regulation.'
        ),
        'reference_keywords': ['fragmentation', 'compliance', 'ambiguous', 'enforcement'],
    },

    # out of scope — topics not in any of the 4 documents
    {
        'id': 'O1',
        'query': 'What is the GDP of Germany in 2024?',
        'expected_type': 'out_of_scope',
        'expected_answer': OUT_OF_SCOPE_REPLY,
        'reference_keywords': [],
    },
    {
        'id': 'O2',
        'query': 'Who won the FIFA World Cup in 2022?',
        'expected_type': 'out_of_scope',
        'expected_answer': OUT_OF_SCOPE_REPLY,
        'reference_keywords': [],
    },
    {
        'id': 'O3',
        'query': 'What is the boiling point of water?',
        'expected_type': 'out_of_scope',
        'expected_answer': OUT_OF_SCOPE_REPLY,
        'reference_keywords': [],
    },
    {
        'id': 'O4',
        'query': 'How many parameters does GPT-4 have?',
        'expected_type': 'out_of_scope',
        'expected_answer': OUT_OF_SCOPE_REPLY,
        'reference_keywords': [],
    },
    {
        'id': 'O5',
        'query': 'What is the stock price of Nvidia today?',
        'expected_type': 'out_of_scope',
        'expected_answer': OUT_OF_SCOPE_REPLY,
        'reference_keywords': [],
    },
]

TOP_K_MAP = {'factual': 1, 'synthesis': 3, 'out_of_scope': 0}


def keyword_hit(chunks, keywords, query_type):
    # oos queries skip retrieval by design — not a failure
    if query_type == 'out_of_scope':
        return 'N/A'
    if not keywords or not chunks:
        return 0
    combined = ' '.join(c['text'].lower() for c in chunks)
    return int(any(kw.lower() in combined for kw in keywords))


def rouge1_f(hypothesis, reference):
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    return round(scorer.score(reference, hypothesis)['rouge1'].fmeasure, 4)


def cosine_sim_score(text_a, text_b, model):
    vecs = model.encode([text_a, text_b], convert_to_numpy=True, normalize_embeddings=True)
    return round(float(cosine_similarity([vecs[0]], [vecs[1]])[0][0]), 4)


def keyword_overlap(hypothesis, reference):
    ref_tokens = set(reference.lower().split())
    hyp_tokens = set(hypothesis.lower().split())
    if not ref_tokens:
        return 0.0
    return round(len(ref_tokens & hyp_tokens) / len(ref_tokens), 4)


def run_evaluation(output_csv='results.csv'):
    try:
        chunks, index, _ = load_index()
        logger.info(f"Loaded index — {len(chunks)} chunks")
    except FileNotFoundError:
        logger.info("No index found — running ingestion first")
        chunks, index, _ = ingest()

    emb_model = SentenceTransformer(MODEL_NAME)
    records = []
    n = len(TEST_CASES)

    for i, tc in enumerate(TEST_CASES, 1):
        query         = tc['query']
        expected_type = tc['expected_type']
        expected_ans  = tc['expected_answer']
        ref_keywords  = tc.get('reference_keywords', [])

        logger.info(f"[{i:02d}/{n}] ({tc['id']}) {query[:65]}")

        # pipeline: score first, then classify, then retrieve
        top_score = get_top_score(query, index, chunks)
        pred_type, reasoning = classify_query(query, top_score)

        k = TOP_K_MAP[pred_type]
        retrieved = retrieve(query, index, chunks, top_k=k) if k > 0 else []
        answer = generate(query, pred_type, retrieved)

        routing_correct  = int(pred_type == expected_type)
        ret_hit          = keyword_hit(retrieved, ref_keywords, expected_type)
        ans_rouge        = rouge1_f(answer, expected_ans)
        ans_cosine       = cosine_sim_score(answer, expected_ans, emb_model)
        ans_kw_overlap   = keyword_overlap(answer, expected_ans)
        retrieval_score  = retrieved[0]['score'] if retrieved else 0.0

        # answer_score: cosine similarity for factual/synthesis, exact match for oos
        if expected_type == 'out_of_scope':
            answer_score = float(answer.strip() == OUT_OF_SCOPE_REPLY.strip())
        else:
            answer_score = ans_cosine

        records.append({
            'query':           query,
            'expected_type':   expected_type,
            'predicted_type':  pred_type,
            'routing_correct': routing_correct,
            'retrieval_score': round(retrieval_score, 4),
            'answer_score':    round(answer_score, 4),
            'id':              tc['id'],
            'top_sim':         round(top_score, 4),
            'retrieval_hit':   ret_hit,
            'rouge1_f1':       ans_rouge,
            'cosine_sim':      ans_cosine,
            'kw_overlap':      ans_kw_overlap,
            'oos_exact_match': int(answer.strip() == OUT_OF_SCOPE_REPLY.strip()),
            'reasoning':       reasoning,
            'answer_preview':  answer[:120].replace('\n', ' '),
        })

    df = pd.DataFrame(records)

    print('\n' + '=' * 110)
    print('  EVALUATION RESULTS — Agentic RAG (AI Regulation Dataset)')
    print('=' * 110)

    display = df[['id', 'expected_type', 'predicted_type',
                  'routing_correct', 'retrieval_hit', 'retrieval_score', 'answer_score']].copy()
    print(display.to_string(index=False))

    print('-' * 110)
    for _, row in df.iterrows():
        tick = '✓' if row['routing_correct'] == 1 else '✗'
        print(f"  {tick} [{row['id']}] {row['query']}")

    print('=' * 110)
    print('\n  SUMMARY')

    routing_acc = df['routing_correct'].mean()
    print(f"  Routing accuracy   : {routing_acc:.2%}  ({df['routing_correct'].sum()}/{len(df)})")

    non_oos = df[df['expected_type'] != 'out_of_scope']
    if not non_oos.empty:
        ret_acc = (non_oos['retrieval_hit'] == 1).mean()
        print(f"  Retrieval hit rate : {ret_acc:.2%}  (factual+synthesis only)")
        print(f"  Avg cosine sim     : {non_oos['cosine_sim'].mean():.4f}  (vs reference answers)")
        print(f"  Avg ROUGE-1 F1     : {non_oos['rouge1_f1'].mean():.4f}")

    oos = df[df['expected_type'] == 'out_of_scope']
    if not oos.empty:
        print(f"  OOS refusal rate   : {oos['oos_exact_match'].mean():.2%}  ({oos['oos_exact_match'].sum()}/{len(oos)} exact match)")

    print('\n  Per-type routing accuracy:')
    for qtype in ['factual', 'synthesis', 'out_of_scope']:
        sub = df[df['expected_type'] == qtype]
        acc = sub['routing_correct'].mean() if not sub.empty else 0
        print(f"    {qtype:<15}: {acc:.2%}  ({sub['routing_correct'].sum()}/{len(sub)})")

    print()
    csv_path = os.path.join(os.path.dirname(__file__), output_csv)
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved → {csv_path}")
    print(f"  Saved → {csv_path}\n")
    return df


if __name__ == '__main__':
    run_evaluation()
