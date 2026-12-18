import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.embeddings.embedder import model


def tokenize(text):
    """Lowercase words and numbers: 'QTestBench' -> 'qtestbench'."""
    return re.findall(r"\w+", text.lower())


def build_bm25(chunks):
    """Build the word-search index (done once, like the FAISS index)."""
    return BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])


def hybrid_retrieve(question, index, chunks, bm25, k=5, pool=20, rrf_k=60):
    """Merge the meaning search and the word search with Reciprocal Rank Fusion.

    Each search gives a ranked list. A chunk earns 1 / (rrf_k + rank) points
    from each list, so a chunk that is high in both lists wins.
    """
    # 1. search by meaning (embeddings)
    query = model.encode([question], normalize_embeddings=True)
    _, dense_ids = index.search(query, pool)
    dense_ranking = [int(i) for i in dense_ids[0] if i != -1]

    # 2. search by words (BM25)
    scores = bm25.get_scores(tokenize(question))
    word_ranking = [int(i) for i in np.argsort(scores)[::-1][:pool] if scores[i] > 0]

    # 3. merge the two rankings
    points = {}
    for ranking in (dense_ranking, word_ranking):
        for rank, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (rrf_k + rank)

    best = sorted(points, key=points.get, reverse=True)[:k]

    return [(chunks[i], points[i]) for i in best]
