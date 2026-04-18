import argparse
from dotenv import load_dotenv
from ingestion import load_index, ingest
from retriever import retrieve, get_top_score
from router import classify_query
from generator import generate
from utils import logger

load_dotenv()

TOP_K = {'factual': 1, 'synthesis': 3, 'out_of_scope': 0}


def run_query(query, chunks, index):
    score = get_top_score(query, index, chunks)
    query_type, reasoning = classify_query(query, score)

    k = TOP_K[query_type]
    retrieved = retrieve(query, index, chunks, top_k=k) if k > 0 else []
    answer = generate(query, query_type, retrieved)

    return {
        'query':      query,
        'query_type': query_type,
        'reasoning':  reasoning,
        'top_score':  score,
        'retrieved':  retrieved,
        'answer':     answer,
    }


def print_result(r):
    W = 70
    print(f"\n{'═' * W}")

    print(f"  STEP 1 │ Query")
    print(f"  {'─' * (W-4)}")
    print(f"  {r['query']}")

    print(f"\n  STEP 2 │ Routing")
    print(f"  {'─' * (W-4)}")
    print(f"  Type      : {r['query_type'].upper()}")
    print(f"  Reasoning : {r['reasoning']}")
    print(f"  Score     : {r['top_score']:.3f}  (threshold=0.30)")

    print(f"\n  STEP 3 │ Retrieved chunks")
    print(f"  {'─' * (W-4)}")
    if r['retrieved']:
        for i, c in enumerate(r['retrieved'], 1):
            preview = c['text'][:100].replace('\n', ' ').strip()
            print(f"  [{i}] {c['source']}  (score={c['score']:.3f})")
            print(f"      \"{preview}…\"")
    else:
        print("  None — out_of_scope, retrieval skipped")

    print(f"\n  STEP 4 │ Answer")
    print(f"  {'─' * (W-4)}")
    # wrap long answers for readability
    words, line, lines = r['answer'].split(), [], []
    for w in words:
        if sum(len(x) + 1 for x in line) + len(w) > W - 4:
            lines.append(' '.join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        lines.append(' '.join(line))
    for ln in lines:
        print(f"  {ln}")
    print(f"{'═' * W}\n")


def main():
    parser = argparse.ArgumentParser(description='Agentic RAG — AI Regulation QA')
    parser.add_argument('--query',   type=str, default=None)
    parser.add_argument('--reindex', action='store_true')
    args = parser.parse_args()

    if args.reindex:
        chunks, index, _ = ingest()
    else:
        try:
            chunks, index, _ = load_index()
            logger.info(f"Loaded index — {len(chunks)} chunks")
        except FileNotFoundError:
            logger.info("No index found — running ingestion")
            chunks, index, _ = ingest()

    if args.query:
        print_result(run_query(args.query, chunks, index))
        return

    print("\n  Agentic RAG — AI Regulation Q&A")
    print("  Type 'quit' to exit.\n")
    while True:
        try:
            query = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not query:
            continue
        if query.lower() in ('quit', 'exit', 'q'):
            print("Exiting.")
            break
        print_result(run_query(query, chunks, index))


if __name__ == '__main__':
    main()
