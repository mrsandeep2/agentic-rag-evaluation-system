import numpy as np
from sentence_transformers import SentenceTransformer
from ingestion import MODEL_NAME

_model = None

def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_query(query):
    vec = _get_model().encode([query], convert_to_numpy=True, normalize_embeddings=True)
    return vec.astype(np.float32)


def get_top_score(query, index, chunks):
    scores, indices = index.search(embed_query(query), 1)
    if indices[0][0] == -1:
        return 0.0
    return float(scores[0][0])


def retrieve(query, index, chunks, top_k=3):
    scores, indices = index.search(embed_query(query), top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = dict(chunks[idx])
        chunk['score'] = float(score)
        results.append(chunk)
    results.sort(key=lambda x: x['score'], reverse=True)
    return results
