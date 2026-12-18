from src.embeddings.embedder import model

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker = None


def get_reranker():
    """Load the re-ranking model the first time it is needed (about 90 MB)."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER_NAME)
    return _reranker


def rerank_retrieve(question, index, chunks, k=5, pool=30):
    """Two steps: a fast search picks `pool` chunks, then the re-ranker
    reads each one together with the question and keeps the best `k`."""
    # 1. fast search by meaning: take a pool of candidates
    query = model.encode([question], normalize_embeddings=True)
    _, ids = index.search(query, pool)
    candidates = [int(i) for i in ids[0] if i != -1]

    # 2. the re-ranker scores each (question, chunk) pair
    pairs = [(question, chunks[i]["text"]) for i in candidates]
    scores = get_reranker().predict(pairs)

    best = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)[:k]

    return [(chunks[i], float(score)) for i, score in best]
