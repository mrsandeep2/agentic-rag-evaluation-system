import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from utils import load_document, logger

DATA_DIR    = os.path.join(os.path.dirname(__file__), 'data')
INDEX_PATH  = os.path.join(os.path.dirname(__file__), 'faiss.index')
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), 'chunks.pkl')
MODEL_NAME  = 'all-MiniLM-L6-v2'
CHUNK_SIZE  = 400  # words — large enough for one regulatory section
OVERLAP     = 80   # keep overlap so context doesn't break at boundaries
SUPPORTED   = ('.txt', '.md', '.pdf', '.docx', '.doc')


def chunk_text(text, source, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    chunks, start, idx = [], 0, 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append({
            'text': ' '.join(words[start:end]),
            'source': source,
            'chunk_id': f"{source}::chunk_{idx}"
        })
        idx += 1
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def ingest(data_dir=DATA_DIR, index_path=INDEX_PATH, chunks_path=CHUNKS_PATH):
    doc_files = sorted([
        f for f in os.listdir(data_dir)
        if os.path.splitext(f)[1].lower() in SUPPORTED and not f.startswith('.')
    ])
    if not doc_files:
        raise FileNotFoundError(f"No documents found in {data_dir}")

    logger.info(f"Found {len(doc_files)} document(s)")
    all_chunks = []
    for fname in doc_files:
        text = load_document(os.path.join(data_dir, fname))
        if not text.strip():
            logger.warning(f"Skipping empty file: {fname}")
            continue
        chunks = chunk_text(text, fname)
        logger.info(f"  {fname}: {len(text.split())} words → {len(chunks)} chunks")
        all_chunks.extend(chunks)

    logger.info(f"Total chunks: {len(all_chunks)}")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        [c['text'] for c in all_chunks],
        batch_size=32, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, index_path)

    with open(chunks_path, 'wb') as f:
        pickle.dump({'chunks': all_chunks, 'embeddings': embeddings}, f)

    logger.info(f"Index saved → {index_path}")
    return all_chunks, index, embeddings


def load_index(index_path=INDEX_PATH, chunks_path=CHUNKS_PATH):
    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        raise FileNotFoundError("Index not found — run: python ingestion.py")
    index = faiss.read_index(index_path)
    with open(chunks_path, 'rb') as f:
        data = pickle.load(f)
    return data['chunks'], index, data['embeddings']


if __name__ == '__main__':
    ingest()
